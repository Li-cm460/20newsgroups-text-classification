"""在 PyCharm 运行本文件训练 BiLSTM，按验证集 Macro-F1 保存最佳模型。"""
# 直接运行：训练集和验证集的词编号、有效长度、标签 → bilstm.pt 与验证记录。
#       每轮计算复用 train_textcnn.py 的 run_epoch。
import json
import sys
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from src.data.split_data import load_splits, write_table
from src.data.text_dataset import BATCH_SIZE, MAX_LEN, PAD_ID, get_loaders
from src.models.bilstm import BiLSTM
# 复用之前的单轮训练函数。它只调用传入的模型，不会启动 TextCNN 的训练。
from src.training.train_textcnn import run_epoch

SEED = 42
LR = 0.002
MAX_EPOCHS = 15
PATIENCE = 3
CHECKPOINT = ROOT / "checkpoints" / "bilstm.pt"
METRICS = ROOT / "results" / "metrics"


# 功能：重新构建网络，加载最佳轮的权重，保存逐篇预测及汇总指标。
# 作用：检查模型能否正确恢复，并保留样本编号供三个模型对照分析。
# 输入：loader 按批取验证数据，rows 是同顺序的验证样本列表，
#       criterion 是损失函数，device 指定计算设备。
# 输出：重新加载 bilstm.pt 并核对 Macro-F1，保存 bilstm_val.csv 和 bilstm_val.json。返回 None。
def verify_best(loader, rows, criterion, device):
    saved = torch.load(CHECKPOINT, map_location=device, weights_only=True)
    model = BiLSTM(**saved["config"]).to(device)
    model.load_state_dict(saved["state_dict"])
    # 不传优化器，run_epoch 会关闭 Dropout 和梯度记录，只进行验证。
    scores, predictions = run_epoch(model, loader, criterion, device)
    if abs(scores["macro_f1"] - saved["val_macro_f1"]) > 1e-8:
        raise ValueError("重新加载后的 Macro-F1 与保存时不一致。")

    names = saved["label_names"]
    records = []
    # 验证集未打乱顺序，预测编号依次对应原始样本。
    for row, pred in zip(rows, predictions, strict=True):
        records.append({"sample_id": row["sample_id"], "真实类别": row["category"],
                        "预测类别": names[pred], "是否正确": "是" if row["label"] == pred else "否"})
    path = ROOT / "results" / "predictions" / "bilstm_val.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    write_table(path, records)
    scores.update(best_epoch=saved["epoch"], total=len(rows),
                  correct=sum(r["是否正确"] == "是" for r in records),
                  parameters=sum(p.numel() for p in model.parameters()))
    report = json.dumps(scores, indent=2)
    (METRICS / "bilstm_val.json").write_text(report, encoding="utf-8")
    print("恢复最佳权重后的验证结果", report)


# 功能：加载相同的训练集和验证集，逐轮训练 BiLSTM，记录成绩并执行早停。
# 作用：保持与 TextCNN 一致的评价方式，避免根据官方测试集选择模型。
# 输入：无需传参。内部读取固定划分，
#       每批含词编号 (B, 384)、有效长度 (B,) 和标签 (B,)，B 是当前批的篇数。
# 输出：保存 checkpoints/bilstm.pt（含权重、词表和配置）、bilstm_history.csv 及最佳轮验证结果。返回 None。
def main():
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("计算设备", torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU")
    train_loader, val_loader, vocab = get_loaders(seed=SEED)
    train, val = load_splits()
    names = {r["label"]: r["category"] for r in train}
    config = dict(vocab_size=len(vocab), embed_dim=128, hidden_size=128,
                  dropout=0.5, num_classes=len(names), pad_id=PAD_ID)
    model = BiLSTM(**config).to(device)
    # 交叉熵接收 (B, 20) 的原始分数和 (B,) 的标签，输出一个标量。
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    METRICS.mkdir(parents=True, exist_ok=True)
    history = []
    best_f1, best_epoch = -1.0, 0

    for epoch in range(1, MAX_EPOCHS + 1):
        # 传入优化器：每批清空梯度、前向计算、反向传播并更新参数。
        tr, _ = run_epoch(model, train_loader, criterion, device, optimizer)
        # 不传优化器：固定本轮结束时的权重，完整评估验证集。
        va, _ = run_epoch(model, val_loader, criterion, device)
        history.append({"轮次": epoch, "训练损失": tr["loss"], "验证损失": va["loss"],
                        "训练准确率": tr["accuracy"], "验证准确率": va["accuracy"],
                        "训练Macro-F1": tr["macro_f1"], "验证Macro-F1": va["macro_f1"]})
        write_table(METRICS / "bilstm_history.csv", history)
        print(f"第 {epoch} 轮  训练损失 {tr['loss']:.4f}  验证损失 {va['loss']:.4f}  "
              f"训练准确率 {tr['accuracy']:.2%}  验证准确率 {va['accuracy']:.2%}  "
              f"验证 Macro-F1 {va['macro_f1']:.4f}", flush=True)

        # 每轮只与历史最高分比较。保存词表，保证以后每个词仍对应相同的向量行号。
        if va["macro_f1"] > best_f1:
            best_f1, best_epoch = float(va["macro_f1"]), epoch
            torch.save({
                "state_dict": model.state_dict(), "config": config, "vocab": vocab,
                "label_names": names, "max_len": MAX_LEN, "epoch": epoch,
                "val_macro_f1": best_f1, "seed": SEED,
                "batch_size": BATCH_SIZE, "learning_rate": LR,
            }, CHECKPOINT)
        elif epoch - best_epoch >= PATIENCE:
            print(f"连续 {PATIENCE} 轮未刷新最佳成绩，停止训练。")
            break
    verify_best(val_loader, val, criterion, device)


if __name__ == "__main__":
    main()
