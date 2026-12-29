"""读取 TextCNN 调参日志，核对结果并绘图。直接运行，无需重新训练或加载测试数据。"""
# 直接运行：调参记录和逐篇验证预测 → 检查成绩，画出三张调参图。只读取已有实验结果，无需重新训练。
import csv
import json
from pathlib import Path
from statistics import mean, stdev

import sys

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from src.evaluation.plot_style import BLUE, ORANGE, TEAL, FIGURES, plt, save
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator, MaxNLocator

LOGS = ROOT / "results" / "logs" / "textcnn_tuning"
METRICS = ROOT / "results" / "metrics"


# 功能：按列名读取 CSV。
# 作用：与项目中 write_table 写入的带中文表头的表格对应。
# 输入：path 是要读取的 CSV 文件路径。首行是各列的名称。
# 输出：返回字典组成的列表，一个字典对应一行。读取的单元格值是字符串，计算时再转成数值。
def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


# 功能：逐一核对配置、训练日志和最佳轮指标，本地有逐篇预测时还会从头复算。
# 作用：仓库只需保存数值日志，未随仓库发布的验证预测不妨碍复现三张图。
# 输入：plan 为当次实验的参数记录，summary 是五组汇总表。
# 输出：返回每组、每项指标的三次实测值 scores 和逐轮日志 history。
def check_results(plan, summary):
    path = ROOT / "results" / "predictions" / "textcnn_tuning_val.csv"
    predictions = read_csv(path) if path.exists() else None
    if predictions is not None:
        actual = [r["真实类别"] for r in predictions]
        if len(actual) != plan["val_size"] or len({r["sample_id"] for r in predictions}) != len(actual):
            raise ValueError("验证样本数量或编号有误。")
    runs = {f"{r['组别']}_{r['种子']}": r for r in read_csv(METRICS / "textcnn_tuning_runs.csv")}
    scores, history = {}, {}
    fields = ["验证准确率", "验证Macro-F1"]
    for trial, row in zip(plan["trials"], summary, strict=True):
        key = trial["id"]
        if key != row["组别"]:
            raise ValueError("实验配置与结果顺序不一致。")
        scores[key] = {field: [] for field in fields}
        for seed in plan["seeds"]:
            tag = f"{key}_{seed}"
            log = read_csv(LOGS / f"{tag}.csv")
            history[tag] = log
            best = max(log, key=lambda r: float(r["验证Macro-F1"]))
            if best["轮次"] != runs[tag]["最佳轮"]:
                raise ValueError(f"{tag} 最佳轮与日志不符。")
            values = [float(best[k]) for k in fields]
            np.testing.assert_allclose(values, [float(runs[tag][k]) for k in fields], atol=1e-10)
            if predictions is not None:
                pred = [r[tag] for r in predictions]
                np.testing.assert_allclose(
                    [accuracy_score(actual, pred), f1_score(actual, pred, average="macro", zero_division=0)],
                    values, atol=1e-10)
            for field in fields:
                scores[key][field].append(float(best[field]))
        for field in fields:
            np.testing.assert_allclose(mean(scores[key][field]), float(row["平均" + field]), atol=1e-10)
        np.testing.assert_allclose(stdev(scores[key][fields[1]]), float(row["标准差"]), atol=1e-10)
    return scores, history


# 功能：用点显示三次独立训练，用菱形和误差线显示均值及样本标准差。
# 作用：区分不同配置的平均差异和同一配置内部的波动。
# 输入：summary 为各组说明，scores 为每组在不同随机种子下的验证准确率和宏平均 F1。
# 输出：保存 textcnn_tuning.png，返回 None。
def plot_summary(summary, scores):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.91), sharey=True)
    fig.subplots_adjust(left=.205, right=.965, top=.84, bottom=.265, wspace=.13)
    labels = [row["组别"] + "  " + row["改动"].replace("丢弃率", "Dropout") for row in summary]
    for ax, (field, label) in zip(axes, [("验证准确率", "验证集 Accuracy（%）"),
                                       ("验证Macro-F1", "验证集 Macro-F1（%）")]):
        for i, row in enumerate(summary):
            values = np.array(scores[row["组别"]][field]) * 100
            # 轻微纵向错开三次观测，避免相近的得分相互遮挡。
            ax.scatter(values, i + np.linspace(-.27, -.13, len(values)),
                       s=26, color=ORANGE, zorder=3)
            ax.errorbar(values.mean(), i + .11, xerr=values.std(ddof=1), capsize=4,
                        marker="D", color=BLUE, markersize=6, linewidth=1.5, zorder=4)
        ax.set_yticks(range(len(labels)), labels, fontsize=10.5)
        ax.set(ylim=(len(labels)-.5, -.5), xlabel=label)
        ax.xaxis.set_major_locator(MultipleLocator(.5))
        ax.xaxis.set_major_formatter("{x:.1f}")
        ax.margins(x=.1)
    axes[0].set_ylabel("实验配置")
    handles = [Line2D([], [], marker="o", color=ORANGE, ls="none", label="单次结果"),
               Line2D([], [], marker="D", color=BLUE, label="均值 ± 1 个样本标准差")]
    fig.legend(handles=handles, loc="lower right", ncol=2, bbox_to_anchor=(.973, .012))
    save(fig, "TextCNN 五组配置的验证表现（每组重复 3 次）", FIGURES / "textcnn_tuning.png")


# 功能：比较同一种子下的 A 组和 E 组，用不同线型和标记区分配置。
# 作用：展示下一轮学习率何时变化，以及它与验证集指标的关系。
# 输入：plan 是实验参数，history 存放每次实验的逐轮记录。
# 输出：保存四个子图组成的 textcnn_schedule.png，返回 None。
def plot_schedule(plan, history):
    seed = plan["seeds"][0]
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.83))
    fig.subplots_adjust(left=.118, right=.965, top=.89, bottom=.185, wspace=.31, hspace=.44)
    settings = [("A", "A 组  固定学习率", BLUE, "o", "--"),
                ("E", "E 组  分段衰减", ORANGE, "s", "-")]
    fields = [("学习率", "学习率"), ("验证Macro-F1", "验证集 Macro-F1（%）"),
              ("验证损失", "验证集 Loss"), ("验证准确率", "验证集 Accuracy（%）")]
    for ax, (field, label) in zip(axes.flat, fields):
        # 训练前几轮两组完全一致，后三幅图从首次调整前一轮开始展示。
        start = 1 if field == "学习率" else plan["step_size"]
        for key, title, color, marker, style in settings:
            log = history[f"{key}_{seed}"][start - 1:]
            epochs = [int(r["轮次"]) for r in log]
            values = [float(r[field]) * (100 if "（%）" in label else 1) for r in log]
            ax.plot(epochs, values, label=title, c=color, marker=marker, ls=style, markersize=4.5,
                    drawstyle="steps-post" if field == "学习率" else "default")
        ax.set(xlabel="训练轮次", ylabel=label)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=12))
        ax.margins(x=.04, y=.12)
        if field == "学习率":
            ax.set_yticks(sorted({float(r["学习率"]) for r in history[f"E_{seed}"]}))
            ax.yaxis.set_major_formatter("{x:.4f}")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower right", ncol=2,
               bbox_to_anchor=(.973, .007))
    save(fig, f"固定学习率与分段衰减的对照（随机种子 {seed}）", FIGURES / "textcnn_schedule.png")


# 功能：找出验证集宏平均 F1 均值最高的一组，绘制第一个种子的完整训练曲线。
# 作用：按轮比较训练和验证表现，观察过拟合并定位最佳轮。
# 输入：plan 为配置，summary 是组间汇总，history 是逐轮记录。
# 输出：保存 textcnn_tuning_learning.png，返回 None。
def plot_learning(plan, summary, history):
    selected = max(summary, key=lambda r: float(r["平均验证Macro-F1"]))
    seed = plan["seeds"][0]
    key = selected["组别"]
    log = history[f"{key}_{seed}"]
    epochs = [int(r["轮次"]) for r in log]
    best = int(max(log, key=lambda r: float(r["验证Macro-F1"]))["轮次"])
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.52))
    fig.subplots_adjust(left=.072, right=.977, top=.80, bottom=.295, wspace=.37)
    for ax, (suffix, label) in zip(axes, [("损失", "Loss（交叉熵）"), ("准确率", "Accuracy（%）"),
                                        ("Macro-F1", "Macro-F1（%）")]):
        for stage, color, marker, line in [("训练", BLUE, "o", "-"), ("验证", TEAL, "s", "--")]:
            values = [float(r[stage + suffix]) * (1 if suffix == "损失" else 100) for r in log]
            ax.plot(epochs, values, color=color, ls=line, marker=marker, markersize=4, label=stage + "集")
        ax.axvline(best, ls=":", color=ORANGE, lw=1.6, label=f"最佳轮（第 {best} 轮）")
        ax.set(xlabel="训练轮次", ylabel=label)
        ax.set_xticks(epochs[::2])
        if suffix != "损失":
            ax.set_ylim(0, 105)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower right", ncol=3,
               bbox_to_anchor=(.977, .007))
    save(fig, f"TextCNN 训练与验证曲线（{key} 组，随机种子 {seed}）",
         FIGURES / "textcnn_tuning_learning.png")


# 功能：先复核预测结果，再导出三张图。
# 作用：修改图表样式时只运行本文件即可。
# 输入：无需传参。内部读取调参日志目录中的 plan.json、汇总表 textcnn_tuning.csv 及相关记录。
# 输出：检查通过后在 results/figures 保存配置对比图、学习率调度图和学习曲线图。返回 None。
def main():
    plan = json.loads((LOGS / "plan.json").read_text(encoding="utf-8"))
    summary = read_csv(METRICS / "textcnn_tuning.csv")
    scores, history = check_results(plan, summary)
    FIGURES.mkdir(parents=True, exist_ok=True)
    plot_summary(summary, scores)
    plot_schedule(plan, history)
    plot_learning(plan, summary, history)
    print(f"已核对 {len(history)} 次训练结果，图片保存到 {FIGURES}")


if __name__ == "__main__":
    main()
