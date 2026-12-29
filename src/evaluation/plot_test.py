"""读取汇总数据，重画五个模型的九幅测试图。无需正文、逐篇预测或模型权重。"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from src.evaluation.plot_style import (BLUE, TEAL, ORANGE, INK, SCALE, FIGURES,
                                       plt, save, confusion)
from src.evaluation.analyze_test import TITLES, METRICS


# 功能：用同一个百分制尺度对比模型，按宏平均 F1 排序。
# 作用：圆点位置表示数值，读者可以直接比较同一模型的两项指标。
# 输入：summary 为五个模型的汇总记录，每项包含模型名、准确率和宏平均 F1。
# 输出：保存 test_comparison.png，返回 None。
def plot_scores(summary):
    rows = sorted(summary, key=lambda r: float(r["Macro-F1"]), reverse=True)
    labels = [r["模型"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    fig.subplots_adjust(left=0.20, right=0.97, bottom=0.18, top=0.84, wspace=0.12)
    y = np.arange(len(rows))
    fields = [("Accuracy", "Accuracy（%）", BLUE), ("Macro-F1", "Macro-F1（%）", TEAL)]
    # 横轴按分数范围自动留白，数字用两位小数，比例乘 100 后标百分号。
    scores = [100 * float(r[key]) for key, _, _ in fields for r in rows]
    left = 5 * np.floor((min(scores) - 1) / 5)
    right = 5 * np.ceil((max(scores) + 2.8) / 5)
    for ax, (key, xlabel, color) in zip(axes, fields):
        values = [float(r[key]) * 100 for r in rows]
        ax.scatter(values, y, s=55, color=color)
        for i, v in enumerate(values):
            ax.annotate(f"{v:.2f}", (v, i), xytext=(8, 0), textcoords="offset points", va="center")
        ax.set(xlim=(left, right), ylim=(len(rows) - 0.5, -0.5), xlabel=xlabel)
        ax.set_xticks(np.arange(left, right + 1, 5))
        ax.set_yticks(y, labels, fontsize=11)
    axes[0].set_ylabel("分类模型")
    save(fig, "五个模型在官方测试集上的分类表现", FIGURES / "test_comparison.png")


# 功能：按对数横轴展示跨多个数量级的参数量、文件大小与耗时。
# 作用：将运行设备写在模型旁，提醒读者注意计时条件。
# 输入：summary 是包含参数量、模型文件大小、运行设备和平均耗时的五行记录。
# 输出：保存 test_efficiency.png，返回 None。
def plot_cost(summary):
    fig, axes = plt.subplots(1, 3, figsize=(13, 5), sharey=True)
    fig.subplots_adjust(left=0.212, right=0.978, top=0.82, bottom=0.19, wspace=0.20)
    labels = [f"{r['模型']} ({r['设备']})" for r in summary]
    fields = [("参数量", "参数量（百万个）", 1e6, BLUE),
              ("文件大小(MiB)", "模型文件大小（MiB）", 1, TEAL),
              ("平均毫秒/篇", "前向时间（毫秒/篇）", 1, ORANGE)]
    for ax, (key, label, unit, color) in zip(axes, fields):
        values = [float(row[key]) / unit for row in summary]
        ax.set_xscale("log")
        low, high = np.log10(min(values)), np.log10(max(values))
        span = max(high - low, 1)
        ax.set_xlim(10 ** (low - span * .12), 10 ** (high + span * .12))
        ax.set_ylim(len(labels) - .5, -.5)
        ax.set_yticks(range(len(labels)), labels)
        ax.set_xlabel(label)
        for i, v in enumerate(values):
            right = np.log10(v) > (low + high) / 2
            ax.scatter(v, i, s=48, color=color)
            ax.annotate(f"{v:.4f}" if key == "平均毫秒/篇" else f"{v:.2f}",
                        (v, i), xytext=(-8 if right else 8, 0), textcoords="offset points",
                        ha="right" if right else "left", va="center", fontsize=10)
    axes[0].set_ylabel("模型与运行设备")
    save(fig, "模型规模与批量推理开销（横轴为对数刻度）", FIGURES / "test_efficiency.png")


# 功能：把五个模型在 20 类上的 F1 排成矩阵，单列标出蒸馏带来的变化。
# 作用：按同一主题横向阅读。右列数值取未舍入的分数计算，正号表示提高。
# 输入：names 为类别名列表，classes 是 100 行分类结果，titles 是模型标识到显示名的字典。
# 输出：保存 test_class_f1.png，返回 None。
def plot_classes(names, classes, titles):
    # 按模型名和类别名定位单元格，表格重排后仍然能对应到正确的类别。
    lookup = {(r["模型"], r["类别"]): float(r["F1"]) for r in classes}
    values = np.array([[lookup[title, name] for title in titles.values()] for name in names])
    delta = values[:, list(titles).index("textcnn_kd")] - values[:, list(titles).index("textcnn")]
    fig, ax = plt.subplots(figsize=(10.24, 8.48))
    fig.subplots_adjust(left=.293, right=.891, bottom=.18, top=.89)
    heat = ax.imshow(values * 100, cmap=SCALE, vmin=0, vmax=100, aspect="auto")
    ax.set_yticks(range(len(names)), names, fontsize=9)
    ax.set_xticks(range(len(titles)), list(titles.values()), fontsize=10)
    ax.set(xlabel="分类模型", ylabel="新闻组主题")
    for i, row in enumerate(values):
        for j, value in enumerate(row):
            ax.text(j, i, f"{value*100:.2f}", ha="center", va="center", fontsize=10,
                    color="white" if value >= .64 else INK)
        ax.text(5.05, i, f"{delta[i]*100:+.2f}", va="center", ha="center",
                color=TEAL if delta[i] >= 0 else ORANGE, fontsize=10)
    ax.text(5.05, -1.18, "蒸馏增减", va="center", ha="center", fontsize=10)
    bar = fig.colorbar(heat, cax=fig.add_axes([.293, .079, .598, .016]), orientation="horizontal")
    bar.set_label("各类别 F1（%）")
    save(fig, "20 个主题的 F1 与蒸馏前后变化（百分点）", FIGURES / "test_class_f1.png")


# 功能：区分蒸馏后改对和新增错误的样本，再按 BERT 的对错分段。
# 作用：比较同一篇文章的两次预测，既展示改进也保留退步。
# 输入：counts 为各类对错组合的篇数字典。
# 输出：保存 test_distillation.png，返回 None。
def plot_distillation(counts):
    fig, ax = plt.subplots(figsize=(10, 3.75))
    fig.subplots_adjust(left=.185, right=.956, bottom=.32, top=.82)
    keys = ["蒸馏后答对", "蒸馏后答错"]
    totals = [int(counts[k]) for k in keys]
    left = np.zeros(2, dtype=int)
    for tag, label, color in [("教师对", "教师预测正确", BLUE), ("教师错", "教师预测错误", ORANGE)]:
        values = np.array([int(counts[k + "且" + tag]) for k in keys])
        bars = ax.barh([0, 1], values, left=left, height=.54, color=color, label=label)
        ax.bar_label(bars, label_type="center", color="white", fontsize=12)
        left += values
    for i, total in enumerate(totals):
        ax.annotate(str(total), (total, i), xytext=(7, 0), textcoords="offset points", va="center")
    ax.set_yticks([0, 1], ["由错变对", "由对变错"], fontsize=11)
    ax.set(xlim=(0, max(totals)*1.11), ylim=(1.5, -.5), xlabel="测试文章数（篇）", ylabel="预测变化")
    fig.legend(loc="lower right", ncol=2, bbox_to_anchor=(.966, .0))
    save(fig, f"TextCNN 蒸馏前后的预测变化（净增答对 {totals[0] - totals[1]} 篇）",
         FIGURES / "test_distillation.png")


# 功能：从汇总表生成全部测试图。作用：即使没有本地逐篇正文，也能独立复现绘图。
# 输入：无需传参，读取 results/metrics 中的测试统计和混淆矩阵。
# 输出：四张对比图和每个模型一张混淆矩阵，共九张 PNG，返回 None。
def draw_all():
    tables = {}
    for name in ["comparison", "classes", "distillation"]:
        with (METRICS / f"test_{name}.csv").open(encoding="utf-8-sig", newline="") as f:
            tables[name] = list(csv.DictReader(f))
    names = json.loads((METRICS / "test_run.json").read_text("utf-8"))["names"]
    matrices = json.loads((METRICS / "test_confusions.json").read_text("utf-8"))
    plot_scores(tables["comparison"])
    plot_cost(tables["comparison"])
    plot_classes(names, tables["classes"], TITLES)
    plot_distillation(tables["distillation"][0])
    for key, title in TITLES.items():
        confusion(np.array(matrices[key]), names, f"{title} 官方测试集混淆矩阵",
                  FIGURES / f"test_{key}_confusion.png")


if __name__ == "__main__":
    draw_all()
