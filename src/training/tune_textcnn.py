"""TextCNN 手动调参实验。只用训练集和验证集，所有新文件与原模型分开存放。"""
# 直接运行：五组配置、三个随机种子和同一数据划分 → 15 次训练记录和五组验证均分。
#       使用单独目录保存调参权重。
import json
import os
import sys
from pathlib import Path
from statistics import mean, stdev

# 在 PyTorch 初始化显卡前设置，配合下面的确定性算法，减少相同种子重跑的差异。
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
from torch import nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from src.data.split_data import load_splits, write_table
from src.data.text_dataset import MAX_LEN, PAD_ID, build_vocab, make_dataset
from src.models.textcnn import TextCNN
from src.training.train_textcnn import run_epoch

PLAN = ROOT / "configs" / "textcnn_tuning.json"
WEIGHTS = ROOT / "checkpoints" / "textcnn_tuning"
LOGS = ROOT / "results" / "logs" / "textcnn_tuning"
METRICS = ROOT / "results" / "metrics"
PREDICTIONS = ROOT / "results" / "predictions" / "textcnn_tuning_val.csv"


# 功能：读取五组超参数，检查每个实验相对 A 组只改动一个因素。
# 作用：把“改了什么”提前固定下来。不根据某一次训练的结果临时增加候选组。
# 输入：无需传参。读取 configs/textcnn_tuning.json 中的配置、种子列表和训练轮数等设置。
# 输出：返回检查后的计划字典 plan。
#       plan["trials"] 列出 A 至 E 五种配置，plan["seeds"] 给出各次的随机种子。
def read_plan():
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    trials = plan["trials"]
    if [t["id"] for t in trials] != list("ABCDE"):
        raise ValueError("请按 A 至 E 的顺序填写五组实验。")
    if len(set(plan["seeds"])) != len(plan["seeds"]) or len(plan["seeds"]) < 2:
        raise ValueError("至少需要两个互不相同的种子，才能比较组内波动。")
    for t in trials:
        if t["schedule"] not in {"fixed", "step"}:
            raise ValueError("schedule 请选择 fixed 或 step。")
    for trial, key in zip(trials[1:], ["lr", "batch_size", "dropout", "schedule"], strict=True):
        changed = [k for k in ("lr", "batch_size", "dropout", "schedule") if trial[k] != trials[0][k]]
        if changed != [key]:
            raise ValueError(f"{trial['id']} 组应只改变 {key}。")
    return plan


# 功能：每次从头训练一个 TextCNN，按验证集 Macro-F1 选出该次的最佳轮。
# 作用：复用原模型的 run_epoch，只改变指定的超参数，禁止接着上一组的权重继续训练。
# 输入：plan 是完整计划，trial 是本次选中的一组配置，seed 是本次随机种子。
#       train_set 是训练数据集，val_loader 是验证加载器，
#       vocab 为词表，names 为类别名映射，device 为计算设备。
# 输出：返回 result（本次最佳轮及其指标等）和 best_preds（最佳轮的验证预测列表）。
#       每次写日志，仅首个种子另存最佳权重。
def train_once(plan, trial, seed, train_set, val_loader, vocab, names, device):
    tag = f"{trial['id']}_{seed}"
    torch.manual_seed(seed)  # 管理随机初始化和 Dropout
    # 每次重建打乱顺序的随机数生成器，同一种子的各组从相同的文章顺序开始。
    loader = DataLoader(train_set, batch_size=trial["batch_size"], shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    config = dict(vocab_size=len(vocab), embed_dim=128, kernels=(3, 4, 5), filters=100,
                  dropout=trial["dropout"], num_classes=len(names), pad_id=PAD_ID)
    model = TextCNN(**config).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=trial["lr"])

    # E 组的 StepLR 每完成 5 轮将学习率乘 0.5，其他组始终用各自的初始学习率。
    scheduler = None
    if trial["schedule"] == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=plan["step_size"], gamma=plan["gamma"])

    print(f"\n{tag}  {trial['name']}，每轮 {len(loader)} 次参数更新", flush=True)
    history, best = [], None
    for epoch in range(1, plan["max_epochs"] + 1):
        # 记下本轮实际使用的学习率。先记录再训练，不能把下一轮的学习率填到本轮。
        lr = optimizer.param_groups[0]["lr"]
        # 输入 (B, 384) 和 (B,)，输出 (B, 20)。C 组 B 通常为 128，其余为 64。
        tr, _ = run_epoch(model, loader, criterion, device, optimizer)
        # 不传 optimizer 就只评分，验证集的 1642 篇文章都不会触发梯度更新。
        va, preds = run_epoch(model, val_loader, criterion, device)
        row = {"轮次": epoch, "学习率": lr, "训练损失": tr["loss"], "验证损失": va["loss"],
               "训练准确率": tr["accuracy"], "验证准确率": va["accuracy"],
               "训练Macro-F1": tr["macro_f1"], "验证Macro-F1": va["macro_f1"]}
        history.append(row)
        write_table(LOGS / f"{tag}.csv", history)
        print(f"{tag}  第 {epoch:2d} 轮  lr={lr:.5f}  验证准确率 {va['accuracy']:.2%}  "
              f"验证 Macro-F1 {va['macro_f1']:.4f}", flush=True)

        if best is None or row["验证Macro-F1"] > best["验证Macro-F1"]:
            # 验证损失和准确率也取同一轮，避免把不同轮次的最优数字拼在一起。
            best, best_preds = row, preds
            # 每组只保留预先指定的首个种子的权重，避免事后挑成绩最高的种子。
            if seed == plan["seeds"][0]:
                torch.save({
                    "state_dict": model.state_dict(), "config": config, "vocab": vocab,
                    "label_names": names, "max_len": MAX_LEN, "epoch": epoch, "seed": seed,
                    "val_macro_f1": float(va["macro_f1"]), "batch_size": trial["batch_size"],
                    "learning_rate": trial["lr"], "trial": trial,
                }, WEIGHTS / f"{tag}.pt")
        elif epoch - best["轮次"] >= plan["patience"]:
            break  # 连续三轮没有超过历史最佳值时早停

        if scheduler is not None:
            scheduler.step()  # 每轮结束后调用一次，影响下一轮，不会更新网络权重

    result = {"组别": trial["id"], "种子": seed, "最佳轮": best["轮次"],
              "结束轮": epoch, "每轮更新次数": len(loader), "最佳轮学习率": best["学习率"],
              "验证损失": best["验证损失"], "验证准确率": best["验证准确率"],
              "验证Macro-F1": best["验证Macro-F1"]}
    return result, best_preds


# 功能：先取每个种子的最佳轮，再计算每组的平均验证分和样本标准差。
# 作用：用均值选配置，标准差描述不同种子下分数的波动，避免只看偶然最高的一次。
# 输入：plan 是实验计划，results 是各次 train_once 返回的结果字典组成的列表，本次共 15 条。
# 输出：保存五组验证均值、标准差和相对 A 组的变化到 textcnn_tuning.csv，
#       打印均分最高的配置。返回 None。
def summarize(plan, results):
    summary = []
    for trial in plan["trials"]:
        rows = [r for r in results if r["组别"] == trial["id"]]
        f1 = [r["验证Macro-F1"] for r in rows]
        summary.append({
            "组别": trial["id"], "改动": trial["name"], "初始学习率": trial["lr"],
            "批量": trial["batch_size"], "Dropout": trial["dropout"], "调度": trial["schedule"],
            "平均验证准确率": mean(r["验证准确率"] for r in rows),
            "平均验证Macro-F1": mean(f1), "标准差": stdev(f1),
        })
    for row in summary:
        row["相对A的F1变化"] = row["平均验证Macro-F1"] - summary[0]["平均验证Macro-F1"]
    write_table(METRICS / "textcnn_tuning.csv", summary)
    # 若分数恰好相同，max 会保留计划中排在前面的那组。
    selected = max(summary, key=lambda r: r["平均验证Macro-F1"])
    print("验证均分最高", selected, flush=True)


# 功能：一次准备好固定数据，依次执行各组训练，并把所有最佳轮的逐篇预测放在同一张表。
# 作用：不同种子只改变训练过程，不改变划分。调参脚本不加载官方测试集或原模型文件。
# 输入：无需传参。内部读取调参计划、训练集和验证集，分别给每组配置使用相同的三个种子。
# 输出：写出计划、逐轮日志、部分模型权重、逐篇验证预测、单次成绩表和分组汇总表。返回 None。
def main():
    plan = read_plan()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    train, val = load_splits()
    vocab = build_vocab(train)  # 词表仍然只统计训练文章
    names = {r["label"]: r["category"] for r in train}
    train_set = make_dataset(train, vocab)
    val_loader = DataLoader(make_dataset(val, vocab), batch_size=64, shuffle=False)
    for folder in (LOGS, METRICS, WEIGHTS, PREDICTIONS.parent):
        folder.mkdir(parents=True, exist_ok=True)
    # 保存实际运行配置，后续画图直接读这份快照。
    snapshot = dict(plan, train_size=len(train), val_size=len(val), vocab_size=len(vocab),
                    pytorch=str(torch.__version__),
                    device=torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU")
    (LOGS / "plan.json").write_text(json.dumps(snapshot, indent=2, ensure_ascii=False), encoding="utf-8")
    print("设备", snapshot["device"], "训练集", len(train), "验证集", len(val), flush=True)

    results = []
    predictions = [{"sample_id": r["sample_id"], "真实类别": r["category"]} for r in val]
    for seed in plan["seeds"]:
        for trial in plan["trials"]:
            result, preds = train_once(plan, trial, seed, train_set, val_loader, vocab, names, device)
            results.append(result)
            for record, pred in zip(predictions, preds, strict=True):
                record[f"{trial['id']}_{seed}"] = names[pred]
            write_table(METRICS / "textcnn_tuning_runs.csv", results)
            write_table(PREDICTIONS, predictions)
    summarize(plan, results)


if __name__ == "__main__":
    main()
