"""运行本文件进行三轮 BERT 全参数微调。只读取本地权重，不接触官方测试集。"""
# 直接运行：本地预训练 BERT、训练集和验证集 → 微调后的模型、分词器和验证记录。
#       B 是一批的篇数，默认最多 8。
import json
import sys
from pathlib import Path
from time import perf_counter

import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from src.data.bert_dataset import BATCH_SIZE, MAX_LEN, MODEL_DIR, get_bert_loaders
from src.data.split_data import write_table
from transformers import BertForSequenceClassification, get_linear_schedule_with_warmup

SEED, EPOCHS, LR = 42, 3, 2e-5
BEST = ROOT / "checkpoints" / "bert_best"
METRICS = ROOT / "results" / "metrics"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_BF16 = DEVICE.type == "cuda" and torch.cuda.is_bf16_supported()


# 功能：微调前检查一批验证输入和分类头，便于及早发现标签数量或数值错误。
# 输入：model 为本地 BERT 分类模型，loader 为验证加载器。
# 输出：得分应为 (当前批量, 20) 且全部有限。异常时停止，检查通过返回 None。
@torch.no_grad()
def check_classifier(model, loader):
    model.eval()
    ids, mask, segments, labels = next(iter(loader))
    logits = model(input_ids=ids.to(DEVICE), attention_mask=mask.to(DEVICE),
                   token_type_ids=segments.to(DEVICE)).logits
    if logits.shape != (len(labels), 20) or not torch.isfinite(logits).all():
        raise ValueError("分类头输出异常，请核对模型配置。")


# 功能：完整遍历训练集或验证集，计算平均损失、准确率、Macro-F1 以及预测编号。
# 作用：两个阶段共用前向计算，只有训练阶段才反向传播和更新参数。
# 输入：model 是 BERT 分类模型，loader 每批提供词元编号、掩码、句段编号各 (B, 256)，以及标签 (B,)。
#       训练时同时传入优化器 optimizer 和学习率调度器 scheduler，验证时省略两者。
# 输出：返回 scores（平均损失、准确率、Macro-F1 字典）和 predictions（本轮每篇的预测编号列表）。
#       只有训练会改权重。
def run_epoch(model, loader, optimizer=None, scheduler=None):
    training = optimizer is not None
    model.train(training)  # 验证时自动关闭 Dropout
    total_loss = 0.0
    actual, predictions = [], []
    start = perf_counter()
    with torch.set_grad_enabled(training):
        for step, batch in enumerate(loader, start=1):
            # B 通常为 8，最后一批可能更小。只把当前批次搬到 GPU。
            ids, mask, segments, labels = (t.to(DEVICE) for t in batch)
            if training:
                optimizer.zero_grad(set_to_none=True)

            # 显卡支持时启用 BF16 混合精度，模型权重保留 FP32。
            with torch.autocast(DEVICE.type, dtype=torch.bfloat16, enabled=USE_BF16):
                out = model(input_ids=ids,             # (B, 256)
                            attention_mask=mask,      # (B, 256)，0 表示忽略填充
                            token_type_ids=segments,  # (B, 256)，单篇输入全为 0
                            labels=labels)            # (B,)，传入后自动计算交叉熵
                loss = out.loss                       # 标量 ()，当前批次的平均损失

            if not torch.isfinite(loss):
                raise FloatingPointError(f"第 {step} 批损失异常")
            if training:
                loss.backward()                        # 分类层和 BERT 主体一起计算梯度
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # 限制过大的梯度
                optimizer.step()                       # 更新模型参数
                scheduler.step()                       # 更新下一批的学习率

            total_loss += loss.item() * len(labels)    # 还原当前批次的损失总和
            actual.extend(labels.tolist())
            predictions.extend(out.logits.argmax(dim=1).tolist())  # (B, 20) → (B,)
            if training and (step == 1 or step % 200 == 0):
                print(f"训练 {step}/{len(loader)} 批，平均损失 {total_loss/len(actual):.4f}，"
                      f"耗时 {perf_counter()-start:.1f} 秒，"
                      f"峰值显存分配 {torch.cuda.max_memory_allocated()/2**30:.2f} GiB", flush=True)

    # 汇总全部文章后再计算 Macro-F1，避免逐批平均 F1 带来偏差。
    scores = dict(loss=total_loss / len(actual), accuracy=float(accuracy_score(actual, predictions)),
                  macro_f1=float(f1_score(actual, predictions, average="macro", zero_division=0)))
    return scores, predictions


# 功能：从本地重新加载验证集表现最好的模型，核对预测并导出结果。
# 作用：保证保存的权重可独立使用，按 sample_id 对齐后续蒸馏与模型比较。
# 输入：loader 是验证加载器，rows 是同顺序的验证样本，
#       best_epoch 是最佳轮号，best_predictions 是该轮的预测列表。
# 输出：核对重载后的逐篇预测，保存 bert_val.csv 和 bert_val.json，打印验证结果。返回 None。
def verify_best(loader, rows, best_epoch, best_predictions):
    model = BertForSequenceClassification.from_pretrained(str(BEST), local_files_only=True).to(DEVICE)
    scores, preds = run_epoch(model, loader)
    if preds != best_predictions:
        raise ValueError("重载后的预测与最佳轮不同，请检查权重和验证集顺序。")
    records = []
    for row, pred in zip(rows, preds, strict=True):
        records.append({"sample_id": row["sample_id"], "真实类别": row["category"],
                        "预测类别": model.config.id2label[pred],
                        "是否正确": "是" if pred == row["label"] else "否"})
    path = ROOT / "results" / "predictions" / "bert_val.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    write_table(path, records)
    scores.update(best_epoch=best_epoch, total=len(rows),
                  correct=sum(r["是否正确"] == "是" for r in records),
                  parameters=sum(p.numel() for p in model.parameters()),
                  max_len=MAX_LEN, batch_size=BATCH_SIZE, seed=SEED, learning_rate=LR)
    report = json.dumps(scores, indent=2)
    (METRICS / "bert_val.json").write_text(report, encoding="utf-8")
    print("重新加载后的验证结果", report)


# 功能：加载本地预训练权重，新增 20 分类头，训练三轮并保存最高验证 Macro-F1。
# 作用：保留预训练语言知识，用课程数据学习主题分类；原始权重和微调权重分开存放。
# 输入：无需传参。读取 pretrained_models/bert-base-uncased 下的本地模型和分词器，
#       以及固定的训练、验证数据。
# 输出：将最佳模型和分词器保存到 checkpoints/bert_best，
#       另存 bert_history.csv 及验证预测、指标。返回 None。
def main():
    torch.manual_seed(SEED)
    print("设备", DEVICE, "BF16", USE_BF16)
    train_loader, val_loader, tokenizer, val = get_bert_loaders(seed=SEED)
    # 类别名称仅用来给输出编号命名。划分脚本已检查训练集、验证集均覆盖 20 类。
    names = {row["label"]: row["category"] for row in val}
    model = BertForSequenceClassification.from_pretrained(
        str(MODEL_DIR), local_files_only=True, num_labels=20, id2label=names,
        label2id={name: idx for idx, name in names.items()},
    ).to(DEVICE)
    check_classifier(model, val_loader)
    # 将整个网络的参数传入优化器，执行全参数微调。
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = EPOCHS * len(train_loader)
    # 前 10% 步数逐渐升高学习率，之后线性降低到 0，减小开始训练时的扰动。
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * steps), steps)
    METRICS.mkdir(parents=True, exist_ok=True)
    history = []
    best_f1 = -1.0
    for epoch in range(1, EPOCHS + 1):
        print(f"第 {epoch}/{EPOCHS} 轮", flush=True)
        tr, _ = run_epoch(model, train_loader, optimizer, scheduler)
        va, preds = run_epoch(model, val_loader)
        history.append({"轮次": epoch, "训练损失": tr["loss"], "验证损失": va["loss"],
                        "训练准确率": tr["accuracy"], "验证准确率": va["accuracy"],
                        "训练Macro-F1": tr["macro_f1"], "验证Macro-F1": va["macro_f1"]})
        write_table(METRICS / "bert_history.csv", history)
        print(history[-1], flush=True)
        if va["macro_f1"] > best_f1:
            best_f1, best_epoch, best_predictions = va["macro_f1"], epoch, preds
            # 保存完整配置、模型参数与分词器，以后可以直接从这个目录加载。
            model.save_pretrained(str(BEST), safe_serialization=True)
            tokenizer.save_pretrained(str(BEST))

    # 先释放训练对象，再加载最佳模型，降低同时占用的显存。
    del model, optimizer, scheduler
    verify_best(val_loader, val, best_epoch, best_predictions)


if __name__ == "__main__":
    main()
