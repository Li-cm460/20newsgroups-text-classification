"""训练集探索。读取两种视图，原始文件保持不变。"""
# 直接运行：原始训练集和过滤后的训练集 → 类别统计表与文章长度图。
import sys
from pathlib import Path

import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.load_data import ROOT, load_train
from src.evaluation.plot_style import BLUE, TEAL, plt, save


# 作用：先观察类别是否均衡、长文有多少，再决定后续的清洗和截断方式。
# 输入：无需传参。内部读取同一批训练帖的原文和去掉邮件头、签名、引用后的正文。
# 输出：打印长度、空文和重复统计，保存 train_class_counts.csv 与 train_overview.png。返回 None。
def main():
    raw = load_train()
    filtered = load_train(remove=("headers", "footers", "quotes"))
    assert (raw.filenames == filtered.filenames).all()

    # 1. 每行代表一篇帖子。数字标签用作类别名称列表的下标。
    df = pd.DataFrame({
        "类别": [raw.target_names[i] for i in raw.target],
        "原文": raw.data,
        "过滤后": filtered.data,
    })
    counts = df["类别"].value_counts().sort_values()
    print(counts.to_string())
    print(f"最多与最少之比 {counts.max() / counts.min():.2f}")

    # 2. 用空白分隔估算长度。这里的词数不等于 BERT 的 token 数。
    lengths = pd.DataFrame({
        column: df[column].str.split().str.len() for column in ("原文", "过滤后")
    })
    print(lengths.describe(percentiles=[0.5, 0.9, 0.95]).round(1))
    words = lengths["过滤后"]
    nonempty = words[words > 0]
    print("过滤后空文本数", int((words == 0).sum()))
    print("非空文本数", len(nonempty))
    print("非空文本长度分位数", nonempty.quantile([0.5, 0.9, 0.95]).round(1).to_dict())
    print(f"非空文本中超过 256 词的比例 {(nonempty > 256).mean():.2%}")
    by_text = df.loc[words > 0].groupby("过滤后", sort=False)["类别"]
    print("非空正文完全相同的组数", int((by_text.size() > 1).sum()))
    print("其中类别有冲突的组数", int((by_text.nunique() > 1).sum()))

    # 3. 保留一张按类别统计的表，便于以后分析过滤是否影响类别比例。
    metrics = ROOT / "results" / "metrics"
    figures = ROOT / "results" / "figures"
    for folder in (metrics, figures):
        folder.mkdir(parents=True, exist_ok=True)
    summary = counts.rename("原始篇数").to_frame()
    summary["过滤后空文本数"] = (words == 0).groupby(df["类别"]).sum()
    summary["过滤后非空篇数"] = summary["原始篇数"] - summary["过滤后空文本数"]
    summary.to_csv(metrics / "train_class_counts.csv", encoding="utf-8-sig")

    # 4. 左侧展示所有原始训练样本，右侧只统计过滤后非空的帖子。
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 6.6))
    fig.subplots_adjust(left=.217, right=.965, wspace=.28, top=.82, bottom=.22)
    bars = left.barh(counts.index, counts.values, color=BLUE, height=0.68)
    left.tick_params(axis="y", labelsize=9)
    left.bar_label(bars, padding=4, fontsize=9)
    left.set(ylabel="新闻组主题", xlim=(0, counts.max() * 1.13), xlabel="帖子数（篇）")
    left.set_title(f"原始训练集 · {len(df):,} 篇", pad=12)

    bins = [0, 32, 64, 128, 256, 512, 1024, float("inf")]
    groups = pd.cut(nonempty, bins).value_counts(sort=False)
    labels = ["1–32", "33–64", "65–128", "129–256", "257–512", "513–1024", ">1024"]
    bars = right.bar(labels, groups.values, color=TEAL)
    right.bar_label(bars, padding=4, fontsize=10)
    right.set_ylim(0, groups.max() * 1.13)
    right.tick_params(axis="x", labelrotation=25)
    right.set(xlabel="每篇文章的长度（词）", ylabel="文章数（篇）",
              title=f"过滤后的非空正文（{len(nonempty):,} 篇）")
    save(fig, "训练集的主题分布与正文长度", figures / "train_overview.png")


if __name__ == "__main__":
    main()
