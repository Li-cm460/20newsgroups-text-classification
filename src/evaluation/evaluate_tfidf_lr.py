"""直接运行本文件，使用已有 TF-IDF + LR 模型评估验证集，并保存三张图。"""
# 直接运行：基线模型和 1,642 篇验证帖 → 三张图、验证指标和错例。这里评估的是验证集。
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score, roc_curve

# 使用非交互式绘图，运行结束后直接在 results/figures 中查看图片。
ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from src.data.split_data import load_splits, write_table

from src.evaluation.plot_style import BLUE, ORANGE, GRAY, FIGURES, plt, save, confusion

METRICS = ROOT / "results" / "metrics"
PREDICTIONS = ROOT / "results" / "predictions"


# 读取之前保存的模型和验证集，返回真实标签、预测标签以及各类别概率。
# 输入：无需传参。读取 checkpoints/tfidf_lr.joblib 和固定划分的验证集。
# 输出：依次返回验证样本 val、20 个类别编号 labels、对应类名 names、
#       每篇的真实编号 actual、预测编号 predicted 和概率矩阵 probs。
#       actual 与 predicted 均为 (1642,)，probs 为 (1642, 20)，每行对应一篇的 20 类概率。
def predict_validation():
    bundle = joblib.load(ROOT / "checkpoints" / "tfidf_lr.joblib")
    model = bundle["model"]
    _, val = load_splits()
    # 概率矩阵的列顺序由模型决定，类别名称必须与它一一对应。
    labels = model.classes_
    names = [bundle["label_names"][label] for label in labels]
    actual = np.array([row["label"] for row in val])
    if not np.array_equal(np.unique(actual), labels) or any(
        bundle["label_names"][r["label"]] != r["category"] for r in val
    ):
        raise ValueError("验证集类别和模型不匹配，请检查模型文件及数据划分。")

    # 每篇文章得到 20 个概率。直接复用训练时的词表，不再调用 fit。
    probs = model.predict_proba([row["tfidf_text"] for row in val])
    # axis=1 表示逐行找最大值，argmax 返回的是列号。
    predicted = labels[probs.argmax(axis=1)]
    return val, labels, names, actual, predicted, probs


# 绘制各类别F1柱状图
# 按 F1 从高到低排列，虚线标出 20 个类别的算术平均值。
# 输入：scores 是形状为 (20,) 的各类 F1 数组，names 是同顺序的 20 个类名。
# 输出：保存 tfidf_lr_f1.png，条形对应各类 F1，虚线表示它们的平均值。返回 None。
def plot_f1(scores, names):
    order = np.argsort(scores)[::-1]
    fig, ax = plt.subplots(figsize=(9, 7))
    fig.subplots_adjust(left=.332, right=.95, top=.89, bottom=.18)
    values = scores[order] * 100
    bars = ax.barh(np.arange(len(names)), values, height=.64, color=BLUE)
    ax.set_yticks(range(len(names)), [names[i] for i in order])
    ax.invert_yaxis()
    ax.set(xlim=(0, 109), xlabel="各类别 F1（%）", ylabel="新闻组主题")
    ax.axvline(scores.mean() * 100, color=ORANGE, ls="--", lw=1.8,
               label=f"Macro-F1 = {scores.mean():.2%}")
    ax.bar_label(bars, fmt="%.2f", padding=5, fontsize=9,
                 bbox=dict(facecolor="white", edgecolor="none", pad=.3))
    fig.legend(loc="lower right", bbox_to_anchor=(.95, .014))
    save(fig, "TF-IDF + LR 在验证集上的各类别表现", FIGURES / "tfidf_lr_f1.png")


# 绘制ROC曲线，计算AUC
# 依次把一个类别当作正类，其他 19 类当作负类，得到 20 条 OvR 曲线。
# 输入：actual 是每篇的真实编号 (1642,)，probs 是类别概率 (1642, 20)，
#       labels 和 names 给出各列对应的编号与名称。
#       scores 是 20 个类别的 F1，用于突出其中最高和最低的类别。
# 输出：返回按类别顺序排列的 20 个 AUC 值组成的列表，同时保存 tfidf_lr_roc.png。
def plot_roc(actual, probs, labels, names, scores):
    fig, ax = plt.subplots(figsize=(7.5, 6.4))
    fig.subplots_adjust(left=.14, right=.955, bottom=.14, top=.86)
    aucs = []
    selected = {scores.argmax(): BLUE, scores.argmin(): ORANGE}
    other_label = "其他类别"
    for i, label in enumerate(labels):
        positive = actual == label
        fpr, tpr, _ = roc_curve(positive, probs[:, i])
        area = roc_auc_score(positive, probs[:, i])
        aucs.append(area)
        if i in selected:
            ax.plot(fpr, tpr, color=selected[i], lw=2, zorder=3,
                    label=f"{names[i]}（AUC = {area:.4f}）")
        else:
            ax.plot(fpr, tpr, color="#98ACBB", lw=.9, alpha=.65,
                    label=other_label)
            other_label = None
    ax.plot([0, 1], [0, 1], "--", color=GRAY, lw=1.3, label="随机排序")
    ax.set(xlim=(0, 1), ylim=(0, 1.015), xlabel="假正率（FPR）", ylabel="真正率（TPR）")
    ax.legend(loc="lower right", frameon=True, edgecolor="none", framealpha=.95)
    save(fig, f"验证集一对其余 ROC 曲线（Macro-AUC = {np.mean(aucs):.4f}）",
         FIGURES / "tfidf_lr_roc.png")
    return aucs


# 保存预测错误的文章
# 导出所有错例，方便对照前两名的概率和文章内容，寻找误判线索。
# 输入：val 是验证样本列表，probs 是按同一顺序排列的概率矩阵 (1642, 20)，names 是每列对应的类别名。
# 输出：返回预测错误的篇数（整数）。有错例时，另存前两名类别、概率和正文节选到 tfidf_lr_errors.csv。
def save_errors(val, probs, names):
    errors = []
    for row, p in zip(val, probs):
        first = p.argmax()
        if names[first] == row["category"]:
            continue
        # 把第一名暂时排除，再找剩余概率中最高的类别。
        remaining = p.copy()
        remaining[first] = -1
        second = remaining.argmax()
        errors.append({
            "sample_id": row["sample_id"], "真实类别": row["category"],
            "预测类别": names[first], "预测概率": round(p[first], 5),
            "第二名": names[second], "第二名概率": round(p[second], 5),
            "正文节选": "原文 | " + row["text"][:200],
        })
    if errors:
        write_table(PREDICTIONS / "tfidf_lr_errors.csv", errors)
    return len(errors)


# 汇总验证集成绩，保存图表和数据，方便后续和深度学习模型对比。
# 输入：无需传参。内部调用 predict_validation() 取得验证样本、真实类别、预测类别和概率等。
# 输出：保存三张图、tfidf_lr_eval.json、tfidf_lr_ovr.csv 以及有误判时的错例表。打印总成绩，返回 None。
def main():
    for folder in (FIGURES, METRICS, PREDICTIONS):
        folder.mkdir(parents=True, exist_ok=True)
    val, labels, names, actual, predicted, probs = predict_validation()
    matrix = confusion_matrix(actual, predicted, labels=labels)
    # average=None 表示保留各类 F1，之后求平均就是 Macro-F1。
    scores = f1_score(actual, predicted, labels=labels, average=None, zero_division=0)
    confusion(matrix, names, "TF-IDF + LR 验证集混淆矩阵", FIGURES / "tfidf_lr_confusion.png")
    plot_f1(scores, names)
    aucs = plot_roc(actual, probs, labels, names, scores)
    total_errors = save_errors(val, probs, names)

    # 用独立的文件保存本次评估结果，保留训练脚本生成的原始记录。
    summary = {
        "total": len(val), "errors": total_errors,
        "accuracy": accuracy_score(actual, predicted),
        "macro_f1": float(scores.mean()), "macro_auc_ovr": float(np.mean(aucs)),
    }
    report = json.dumps(summary, indent=2)
    (METRICS / "tfidf_lr_eval.json").write_text(report, encoding="utf-8")
    write_table(METRICS / "tfidf_lr_ovr.csv", [
        {"类别": name, "真实篇数": matrix[i].sum(), "预测篇数": matrix[:, i].sum(),
         "正确篇数": matrix[i, i], "F1": scores[i], "OvR AUC": aucs[i]}
        for i, name in enumerate(names)
    ])
    print(report)
    print(f"图表已保存至 {FIGURES}")


if __name__ == "__main__":
    main()
