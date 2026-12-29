"""第 2 步：用 BERT 得分和真实标签共同训练 TextCNN。直接运行本文件即可。"""
# 直接运行：训练样本、真实标签和 BERT 得分缓存 → 蒸馏版 TextCNN 及验证结果。
# B 是当前批的文章数。训练批比验证批多一项教师得分，验证时只让学生独立做题。
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from src.data.split_data import load_splits, write_table
from src.data.text_dataset import BATCH_SIZE, MAX_LEN, PAD_ID, build_vocab, make_dataset
from src.distillation.generate_teacher_logits import CACHE, source_fingerprint
from src.models.textcnn import TextCNN
# 和普通 TextCNN 共用验证逻辑、学习率、早停和随机种子，便于公平比较。
from src.training.train_textcnn import LEARNING_RATE, MAX_EPOCHS, PATIENCE, SEED, run_epoch

T = 4.0        # 温度越高，概率分布越平缓。只在计算蒸馏项时使用。
ALPHA = 0.5    # 蒸馏项系数；真实标签项系数为 1 - ALPHA。
BEST = ROOT / "checkpoints" / "textcnn_kd.pt"
METRICS = ROOT / "results" / "metrics"


# 功能：按 sample_id 重排教师得分，返回 (训练文章数, 20) 的浮点张量。
# 作用：确保第 i 行对应同一篇文章，第 j 列在师生两端也代表相同的类别。
# 输入：train 是当前训练样本列表，cache 是从 bert_train_logits.pt 读取的字典，
#       包含样本编号和教师得分等。
# 输出：返回按 train 顺序排列的教师得分张量 (9303, 20)，第 i 行与 train[i] 对应，不记录梯度。
def align_logits(train, cache):
    keys, logits = cache["sample_ids"], cache["logits"]
    wanted = [row["sample_id"] for row in train]
    names = {row["label"]: row["category"] for row in train}
    if len(set(keys)) != len(keys) or set(keys) != set(wanted):
        raise ValueError("教师缓存存在重复、缺失或多余样本，请重新生成。")
    if cache["label_names"] != names or logits.shape != (len(keys), len(names)):
        raise ValueError("教师类别编号或矩阵形状不匹配。")
    if not torch.isfinite(logits).all():
        raise ValueError("教师得分中存在 NaN 或无穷大。")
    # 例如学生第 0 篇文章在缓存第 35 行，则将 logits[35] 放到第 0 行。
    positions = {key: i for i, key in enumerate(keys)}
    order = [positions[key] for key in wanted]
    return logits[order].detach()


# 功能：把每篇文章的词编号、有效长度、标签、教师得分放进同一份 Dataset。
# 作用：DataLoader 打乱样本时四项同步移动，避免两个独立加载器的顺序错乱。
# 输入：train、val 是训练和验证样本列表，teacher_logits 是已对齐到 train 的教师得分 (9303, 20)。
# 输出：依次返回训练加载器、验证加载器和词表字典。训练批含词编号 (B, 384)、长度 (B,)、标签 (B,)
#       和教师得分 (B, 20)，验证批只含前三项。
def make_loaders(train, val, teacher_logits):
    vocab = build_vocab(train)  # 仍用 TextCNN 的 28156 项词表，不使用 BERT 词表
    ids, lengths, labels = make_dataset(train, vocab).tensors
    dataset = TensorDataset(ids, lengths, labels, teacher_logits)
    # 每次取一批：(64,384)、(64,)、(64,)、(64,20)。最后一批是 23 篇。
    generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, generator=generator)
    # 验证集保持三项。验证时只比较学生预测和真实标签，不需要教师得分。
    val_loader = DataLoader(make_dataset(val, vocab), batch_size=BATCH_SIZE, shuffle=False)
    return train_loader, val_loader, vocab


# 功能：计算总损失、硬标签交叉熵和未经温度补偿的 KL 散度，三者都是标量。
# 作用：让同一份学生 logits 同时接受真实类别和教师概率分布的监督。
# 输入：student_logits 和 teacher_logits 是同一批文章的学生、教师原始得分，均为 (B, 20)。
#       labels 是真实类别编号 (B,)，temperature 是温度（默认 4），
#       alpha 是软标签损失的权重（默认 0.5）。
# 输出：依次返回总损失 total、真实标签交叉熵 hard、未乘温度平方的 kl。
#       三者都是形状为 () 的单个数，只有 total 用于反向传播。
def distillation_loss(student_logits, teacher_logits, labels, temperature=T, alpha=ALPHA):
    # 1. 硬标签分支：用学生原始得分 (B,20) 和正确类别编号 (B,) 计算交叉熵。
    hard = F.cross_entropy(student_logits, labels)

    # 2. 软标签分支：每篇文章单独在 20 个类别上做归一化，形状仍为 (B,20)。
    # 教师提供目标概率，学生提供对数概率。detach 保证不向教师传回梯度。
    teacher_probs = F.softmax(teacher_logits.detach() / temperature, dim=1)
    student_log_probs = F.log_softmax(student_logits / temperature, dim=1)

    # 3. PyTorch 参数顺序是学生在前、教师在后，计算方向为 KL(教师 || 学生)。
    # batchmean 先把每篇的 20 项相加，再对 B 篇文章求平均。
    kl = F.kl_div(student_log_probs, teacher_probs, reduction="batchmean")

    # 4. T² 补偿温度升高时梯度尺度的变化。只对 total 调用 backward()。
    total = (1 - alpha) * hard + alpha * temperature**2 * kl
    return total, hard, kl


# 功能：完成一轮学生训练，分别记录总损失、交叉熵、KL 散度和分类表现。
# 作用：每批只更新 TextCNN，整轮按实际样本数汇总，最后一小批不会被过度加权。
# 输入：student 是学生模型，loader 每批提供四项数据，
#       optimizer 更新权重，device 指定计算设备。
# 输出：返回本轮训练指标字典，含平均总损失、交叉熵、KL、准确率和 Macro-F1。学生权重已按批更新。
def train_one_epoch(student, loader, optimizer, device):
    student.train()
    sums = torch.zeros(3, device=device)
    actual, predicted = [], []
    for batch in loader:
        ids, lengths, labels, teacher_logits = (t.to(device) for t in batch)
        optimizer.zero_grad(set_to_none=True)
        # 学生仍然只读自己的词编号和长度。教师分数只进入下一行的损失函数。
        student_logits = student(ids, lengths)             # (B,384) → (B,20)
        total, hard, kl = distillation_loss(student_logits, teacher_logits, labels)
        if not torch.isfinite(total):
            raise FloatingPointError("蒸馏损失异常，已停止本批更新。")
        total.backward()                                 # 两个分支的梯度流回学生
        optimizer.step()                                 # 更新学生的词向量、卷积和分类层
        sums += torch.stack([total, hard, kl]).detach() * len(labels)
        actual.extend(labels.tolist())
        predicted.extend(student_logits.argmax(dim=1).tolist())

    loss, ce, kl_mean = (sums / len(actual)).tolist()
    return {"训练总损失": loss, "训练交叉熵": ce, "训练KL": kl_mean,
            "训练准确率": accuracy_score(actual, predicted),
            "训练Macro-F1": f1_score(actual, predicted, average="macro", zero_division=0)}


# 功能：从硬盘重新加载最佳学生，单独预测验证集，保存汇总指标和逐篇预测。
# 作用：确认没有 BERT 输入时学生仍能独立推理，并核对最佳轮的每条预测。
# 输入：loader 是验证加载器，rows 是同顺序的验证样本，
#       device 是计算设备，best_preds 是最佳轮的预测编号列表。
# 输出：核对通过后保存 textcnn_kd_val.csv 和 textcnn_kd_val.json，打印验证成绩。返回 None。
def verify_best(loader, rows, device, best_preds):
    saved = torch.load(BEST, map_location=device, weights_only=True)
    student = TextCNN(**saved["config"]).to(device)
    student.load_state_dict(saved["state_dict"])
    scores, preds = run_epoch(student, loader, F.cross_entropy, device)
    if preds != best_preds:
        raise ValueError("重新加载后预测不同，请核对验证集顺序和保存的权重。")
    records = [{"sample_id": row["sample_id"], "真实类别": row["category"],
                "预测类别": saved["label_names"][pred],
                "是否正确": "是" if row["label"] == pred else "否"}
               for row, pred in zip(rows, preds, strict=True)]
    path = ROOT / "results" / "predictions" / "textcnn_kd_val.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    write_table(path, records)
    scores.update(best_epoch=saved["epoch"], total=len(rows), temperature=T, alpha=ALPHA,
                  correct=sum(r["是否正确"] == "是" for r in records),
                  parameters=sum(p.numel() for p in student.parameters()))
    report = json.dumps(scores, indent=2)
    (METRICS / "textcnn_kd_val.json").write_text(report, encoding="utf-8")
    print("重新加载最佳学生后的验证成绩", report)


# 功能：从头训练同结构的 TextCNN，按验证 Macro-F1 保存最佳学生并执行早停。
# 作用：仅改变训练目标，保留普通 TextCNN 和微调 BERT 的权重作为独立对照。
# 输入：无需传参。读取固定划分和 bert_train_logits.pt，并核对教师文件与缓存是否匹配。
# 输出：保存 checkpoints/textcnn_kd.pt、逐轮日志 textcnn_kd_history.csv、验证预测和指标。返回 None。
def main():
    if not CACHE.exists():
        raise FileNotFoundError("请先运行 generate_teacher_logits.py 生成教师得分。")
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train, val = load_splits()
    cache = torch.load(CACHE, map_location="cpu", weights_only=True)
    if cache["source_fingerprint"] != source_fingerprint():
        raise ValueError("教师或清洗数据已变动，请重新运行 generate_teacher_logits.py。")
    teacher_logits = align_logits(train, cache)
    train_loader, val_loader, vocab = make_loaders(train, val, teacher_logits)
    config = dict(vocab_size=len(vocab), embed_dim=128, filters=100, kernels=(3, 4, 5),
                  dropout=0.5, num_classes=len(cache["label_names"]), pad_id=PAD_ID)
    student = TextCNN(**config).to(device)  # 重新初始化，不加载普通 TextCNN 的最佳权重
    optimizer = torch.optim.Adam(student.parameters(), lr=LEARNING_RATE)
    print("设备", device, "教师得分", tuple(teacher_logits.shape), "词表", len(vocab))
    METRICS.mkdir(parents=True, exist_ok=True)
    BEST.parent.mkdir(parents=True, exist_ok=True)
    history = []
    best_f1, best_epoch = -1.0, 0
    for epoch in range(1, MAX_EPOCHS + 1):
        tr = train_one_epoch(student, train_loader, optimizer, device)
        # 验证损失只算交叉熵，与普通 TextCNN 一致。比较过拟合时应对照训练交叉熵。
        va, preds = run_epoch(student, val_loader, F.cross_entropy, device)
        history.append({"轮次": epoch, **tr, "验证交叉熵": va["loss"],
                        "验证准确率": va["accuracy"], "验证Macro-F1": va["macro_f1"]})
        write_table(METRICS / "textcnn_kd_history.csv", history)
        print(f"第 {epoch} 轮  总损失 {tr['训练总损失']:.4f}  KL {tr['训练KL']:.4f}  "
              f"验证准确率 {va['accuracy']:.2%}  Macro-F1 {va['macro_f1']:.4f}", flush=True)
        if va["macro_f1"] > best_f1:
            best_f1, best_epoch, best_preds = float(va["macro_f1"]), epoch, preds
            torch.save({
                "state_dict": student.state_dict(), "config": config, "vocab": vocab,
                "label_names": cache["label_names"], "max_len": MAX_LEN, "epoch": epoch,
                "val_macro_f1": best_f1, "seed": SEED, "batch_size": BATCH_SIZE,
                "learning_rate": LEARNING_RATE, "temperature": T, "alpha": ALPHA,
                "source_fingerprint": cache["source_fingerprint"],
            }, BEST)
        elif epoch - best_epoch >= PATIENCE:
            print(f"连续 {PATIENCE} 轮没有刷新最佳成绩，早停。")
            break
    verify_best(val_loader, val, device, best_preds)


if __name__ == "__main__":
    main()
