"""直接运行本文件训练 TextCNN。只用训练集和验证集，不读取官方测试集。"""
# 直接运行：固定划分的训练集和验证集 → textcnn.pt 与验证记录。B 表示当前一批的篇数，默认最多 64。
import json
import sys
from pathlib import Path

import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from src.data.split_data import load_splits, write_table
from src.data.text_dataset import BATCH_SIZE, MAX_LEN, PAD_ID, get_loaders
from src.models.textcnn import TextCNN

SEED = 42
LEARNING_RATE = 0.002
MAX_EPOCHS = 15
PATIENCE = 3  # 验证集 Macro-F1 连续 3 轮没有提高时停止训练。
CHECKPOINT = ROOT / "checkpoints" / "textcnn.pt"
METRICS = ROOT / "results" / "metrics"


# 功能：遍历一个加载器，返回该轮平均损失、准确率、Macro-F1 和预测编号。
# 作用：训练与验证共用评分方式。只有传入优化器时才学习参数。
# 输入：model 是待运行的网络，loader 每批给出词编号 (B, 384)、有效长度 (B,) 和标签 (B,)。
#       criterion 计算损失，device 指定 CPU 或 GPU。传入 optimizer 时训练，省略时只验证。
# 输出：返回指标字典 scores 和预测编号列表 predicted。字典里有整轮平均损失、准确率和 Macro-F1。
#       用训练加载器时列表长 9,303，用验证加载器时长 1,642。调用处用 _ 表示这次不需要该列表。
def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)  # True 开启训练模式，False 等价于 model.eval()，会关掉 Dropout。
    total_loss = 0.0
    actual, predicted = [], []

    # 验证时关闭梯度记录，减少显存占用。
    with torch.set_grad_enabled(training):
        for ids, lengths, labels in loader:
            # 每次只把一批数据搬到显卡。最后一批可能不足 64 篇，B 不能写死。
            ids = ids.to(device)            # (B, 384)
            lengths = lengths.to(device)    # (B,)
            labels = labels.to(device)      # (B,)，每篇文章的正确类别编号

            if training:
                optimizer.zero_grad(set_to_none=True)  # 清除上一批的梯度
            logits = model(ids, lengths)               # 前向传播，得到 (B, 20)
            loss = criterion(logits, labels)           # 当前批次的平均交叉熵，标量 ()
            if training:
                loss.backward()                        # 反向传播，计算各参数的梯度
                optimizer.step()                       # 更新词向量、卷积核和全连接层

            # 平均损失乘以实际批量大小，还原该批次总损失，避免最后一小批权重过大。
            total_loss += loss.item() * labels.size(0)
            actual.extend(labels.tolist())
            predicted.extend(logits.argmax(dim=1).tolist())  # 每行最高分的列号，形状 (B,)

    # 在整轮所有文章上统一计算 F1，不能直接平均每批的 F1。
    scores = {
        "loss": total_loss / len(actual),
        "accuracy": accuracy_score(actual, predicted),
        "macro_f1": f1_score(actual, predicted, average="macro", zero_division=0),
    }
    return scores, predicted


# 功能：重新读取最佳权重，在验证集上逐篇预测并保存结果。
# 作用：确认保存的模型能复现最佳成绩，后续可以按 sample_id 和基线对比。
# 输入：val_loader 按固定顺序取验证样本，criterion 是损失函数，device 是计算设备。
#       内部加载 textcnn.pt。
# 输出：保存 textcnn_val.csv（逐篇预测）和 textcnn_val.json（整体验证成绩等），
#       打印复核结果。返回 None。
def verify_best(val_loader, criterion, device):
    saved = torch.load(CHECKPOINT, map_location=device, weights_only=True)
    model = TextCNN(**saved["config"]).to(device)
    model.load_state_dict(saved["state_dict"])
    scores, preds = run_epoch(model, val_loader, criterion, device)
    if abs(scores["macro_f1"] - saved["val_macro_f1"]) > 1e-8:
        raise ValueError("重新加载后的成绩与保存时不一致，请检查模型和验证集顺序。")

    # 验证加载器没有打乱顺序，每个预测编号都能对应到原来的样本。
    _, val = load_splits()
    names = saved["label_names"]
    records = [
        {"sample_id": row["sample_id"], "真实类别": row["category"],
         "预测类别": names[p], "是否正确": "是" if p == row["label"] else "否"}
        for row, p in zip(val, preds, strict=True)
    ]
    path = ROOT / "results" / "predictions" / "textcnn_val.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    write_table(path, records)
    scores.update(best_epoch=saved["epoch"], total=len(val),
                  correct=sum(r["是否正确"] == "是" for r in records),
                  parameters=sum(p.numel() for p in model.parameters()))
    report = json.dumps(scores, indent=2)
    (METRICS / "textcnn_val.json").write_text(report, encoding="utf-8")
    print("重新加载最佳模型后的验证结果", report)


# 功能：连接加载器、网络、损失函数和优化器，每训练一轮就验证一次。
# 作用：按验证集 Macro-F1 选择模型，保留完整的学习记录，避免直接使用最后一轮。
# 输入：无需传参。内部取得两个加载器和训练词表，创建 TextCNN、交叉熵损失函数和 Adam 优化器。
# 输出：保存 checkpoints/textcnn.pt（含权重、词表和配置）、textcnn_history.csv 及验证结果。
#       返回 None，训练好的参数需要从文件里读取。
def main():
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("训练设备", torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU")
    train_loader, val_loader, vocab = get_loaders(seed=SEED)
    # 类别名称仅用于读懂预测结果，模型的输入只有词编号和有效长度。
    train, _ = load_splits()
    names = {r["label"]: r["category"] for r in train}
    config = dict(vocab_size=len(vocab), embed_dim=128, filters=100, kernels=(3, 4, 5),
                  dropout=0.5, num_classes=len(names), pad_id=PAD_ID)
    model = TextCNN(**config).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    METRICS.mkdir(parents=True, exist_ok=True)

    best_f1, best_epoch = -1.0, 0
    history = []
    for epoch in range(1, MAX_EPOCHS + 1):
        # 训练阶段传入优化器，验证阶段省略它，验证集只评分、不更新权重。
        tr, _ = run_epoch(model, train_loader, criterion, device, optimizer)
        val, _ = run_epoch(model, val_loader, criterion, device)
        history.append({"轮次": epoch, "训练损失": tr["loss"], "验证损失": val["loss"],
                        "训练准确率": tr["accuracy"], "验证准确率": val["accuracy"],
                        "训练Macro-F1": tr["macro_f1"], "验证Macro-F1": val["macro_f1"]})
        write_table(METRICS / "textcnn_history.csv", history)
        print(f"第 {epoch:2} 轮  训练损失 {tr['loss']:.4f}  验证损失 {val['loss']:.4f}  "
              f"训练准确率 {tr['accuracy']:.2%}  验证准确率 {val['accuracy']:.2%}  "
              f"验证 Macro-F1 {val['macro_f1']:.4f}", flush=True)

        # 保存词表以固定每个词对应的行号，后续推理也要使用同一张表。
        if val["macro_f1"] > best_f1:
            best_f1, best_epoch = val["macro_f1"], epoch
            torch.save({
                "state_dict": model.state_dict(), "config": config, "vocab": vocab,
                "label_names": names, "max_len": MAX_LEN, "epoch": epoch,
                "val_macro_f1": float(best_f1), "seed": SEED,
                "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE,
            }, CHECKPOINT)
        elif epoch - best_epoch >= PATIENCE:
            print(f"连续 {PATIENCE} 轮未提升，早停。")
            break
    verify_best(val_loader, criterion, device)


if __name__ == "__main__":
    main()
