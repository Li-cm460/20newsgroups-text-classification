"""只在官方训练集上做词频探索，不保存模型词表。"""
# 直接运行：过滤后的训练帖 → train_top_words.csv、train_keywords.csv 和 train_words.png。
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.load_data import ROOT, load_train
from src.evaluation.plot_style import BLUE, TEAL, ORANGE, plt, save

# 对单词进行分析
# 输入：无需传参。内部只读取官方训练集，跳过过滤后没有正文的帖子。
# 输出：依次返回两张表。frequency 每个词一行，keywords 每个类别取 10 个代表词，共 200 行。
def analyze():
    train = load_train(remove=("headers", "footers", "quotes"))
    # 排除空白正文，保留类别和文本之间的一一对应关系。
    keep = np.array([bool(text.strip()) for text in train.data])
    texts = [text for text in train.data if text.strip()]
    labels = train.target[keep]

    # 只统计至少含三个英文字母的独立单词，过滤常见英语停用词。
    counter = CountVectorizer(stop_words="english", token_pattern=r"(?u)\b[a-z]{3,}\b")
    counts = counter.fit_transform(texts)  # 行是帖子，列是单词
    words = counter.get_feature_names_out()
    present = counts > 0  # 同一个词出现多次，也只算一篇
    totals = np.asarray(counts.sum(axis=0)).ravel()
    docs = np.asarray(present.sum(axis=0)).ravel()
    frequency = pd.DataFrame({"单词": words, "总次数": totals, "含词篇数": docs})
    frequency = frequency.sort_values("总次数", ascending=False, kind="stable")

    # 每类选出覆盖率比其他 19 类合计高得最多的 10 个词。
    tables = []
    for label, name in enumerate(train.target_names):
        mask = labels == label
        n = int(mask.sum())
        hits = np.asarray(present[mask].sum(axis=0)).ravel()
        inside = hits / n
        outside = (docs - hits) / (len(texts) - n)
        gap = inside - outside
        top = np.argsort(-gap, kind="stable")[:10]
        tables.append(pd.DataFrame({
            "类别": name, "单词": words[top], "类内含词篇数": hits[top],
            "类内总篇数": n, "类内覆盖率(%)": inside[top] * 100,
            "其他类覆盖率(%)": outside[top] * 100, "差值(百分点)": gap[top] * 100,
        }))
    keywords = pd.concat(tables, ignore_index=True)
    return frequency, keywords


# 作用：比较哪些词出现得多、哪些词更能区分类别。
# 输入：frequency 是全局词频表，keywords 是各类别关键词表，path 是图片的保存路径。
# 输出：把最常见的 10 个词和棒球、冰球各 5 个关键词画在同一张图中，保存到 path。返回 None。
def plot(frequency, keywords, path):
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.8))
    fig.subplots_adjust(left=.145, right=.965, wspace=.36, top=.82, bottom=.24)
    common = frequency.head(10).iloc[::-1]
    bars = left.barh(common["单词"], common["总次数"], color=BLUE, height=0.64)
    left.bar_label(bars, fmt="{:,.0f}", padding=4)
    left.set(ylabel="单词", xlabel="总出现次数（次）", xlim=(0, common["总次数"].max() * 1.18))
    left.set_title("全部主题中出现最多的 10 个词", pad=12)

    # 按行号作图，两个类别即使出现相同关键词也不会重叠。
    ticks = []
    for offset, topic, label, color in [(0, "hockey", "rec.sport.hockey", ORANGE),
                                          (5, "baseball", "rec.sport.baseball", TEAL)]:
        part = keywords[keywords["类别"] == "rec.sport." + topic].head(5).iloc[::-1]
        bars = right.barh(np.arange(5) + offset, part["差值(百分点)"],
                          color=color, label=label, height=0.64)
        ticks.extend(part["单词"])
        right.bar_label(bars, fmt="%.1f", padding=4)
    right.set_yticks(range(len(ticks)), ticks)
    right.set(xlabel="类内与类外的覆盖率之差（百分点）", ylabel="单词", title="两个体育主题各自的前 5 个关键词")
    right.margins(x=.16)
    fig.legend(loc="lower right", ncol=2, bbox_to_anchor=(.965, .02))
    save(fig, "训练集的高频词与主题关键词", path)


if __name__ == "__main__":
    frequency, keywords = analyze()
    metrics = ROOT / "results" / "metrics"
    figures = ROOT / "results" / "figures"
    for folder in (metrics, figures):
        folder.mkdir(parents=True, exist_ok=True)
    frequency.head(100).to_csv(metrics / "train_top_words.csv", index=False, encoding="utf-8-sig")
    keywords.to_csv(metrics / "train_keywords.csv", index=False, encoding="utf-8-sig", float_format="%.3f")
    plot(frequency, keywords, figures / "train_words.png")
    print(frequency.head(10).to_string(index=False))
    print(keywords.groupby("类别").head(1).round(2).to_string(index=False))
