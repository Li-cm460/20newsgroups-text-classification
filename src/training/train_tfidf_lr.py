"""20 Newsgroups 基线实验。直接在 PyCharm 中运行本文件即可。"""
# 直接运行：训练及验证样本中的 tfidf_text 和标签 → 训练好的 TF-IDF 与逻辑回归流水线、验证结果。
import json
import sys
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline

# 从脚本位置找到项目根目录，保证在 PyCharm 里单独运行也能导入 src。
ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from src.data.split_data import load_splits, write_table


# 把每篇帖子的输入文本和正确答案分别取出来，保持顺序一一对应。
# 输入：rows 是训练集或验证集的样本列表，每个字典里有 tfidf_text 字符串和 label 整数。
# 输出：返回 texts 和 labels 两个等长列表。
#       例如 texts[0] 是第一篇的词串，labels[0] 是它的正确类别编号。
def get_inputs(rows):
    # 只把清洗后的词串交给模型。sample_id 里含有类别名，不能当作特征！
    texts = [row["tfidf_text"] for row in rows]
    labels = [row["label"] for row in rows]
    return texts, labels


# 把 TF-IDF 和逻辑回归串起来，确保训练和预测使用相同的词表。
# 输入：无需传参。这里仅设置分词、词频筛选和逻辑回归等参数。
# 输出：返回尚未拟合的 Pipeline。调用 fit 后才得到 23,660 项的词表，训练特征矩阵为 (9303, 23660)。
def build_model():
    #为了得到 TF-IDF 特征矩阵
    vectorizer = TfidfVectorizer(
        tokenizer=str.split,  # 上一步已用空格分词，直接切分可保留 c++ 等技术词。
        token_pattern=None,   # 关闭默认分词规则，避免再次拆词。
        lowercase=False,      # 预处理时已统一大小写。
        min_df=2,             # 只在一篇训练文章里出现过的词不进入词表。
        sublinear_tf=True,    # 用 1 + log(词频) 减弱同一个词反复出现的影响。
        norm="l2",            # 归一化每篇文章的特征，减少文章长度的影响。
    )

    # 逻辑回归为每个类别学习一组词权重，预测时选择得分最高的类别。
    classifier = LogisticRegression(
        solver="saga",  # 适合处理大部分位置都是 0 的稀疏特征。
        alpha=1.0,      # 正则化强度越大，对过大权重的惩罚越强。
        max_iter=500,   # 最多迭代 500 轮，收敛后会提前停止。
        random_state=42,
    )
    return Pipeline([("tfidf", vectorizer), ("lr", classifier)])


# 计算验证集整体成绩，并保存各类别成绩和逐篇预测，方便分析错例。
# 输入：val 是验证样本，y_true 和 y_pred 分别是 1,642 篇的真实和预测编号，names 把编号映射到类别名。
# 输出：保存 tfidf_lr_val.json、tfidf_lr_classes.csv 和 tfidf_lr_val.csv，
#       打印准确率和 Macro-F1。返回 None。
def evaluate(val, y_true, y_pred, names):
    metrics = ROOT / "results" / "metrics"
    predictions = ROOT / "results" / "predictions"
    metrics.mkdir(parents=True, exist_ok=True)
    predictions.mkdir(parents=True, exist_ok=True)

    # 按标签编号排列类别名，让报告里的每一行都对应正确的主题。
    labels = sorted(names)
    report = classification_report(
        y_true, y_pred, labels=labels, target_names=[names[i] for i in labels],
        output_dict=True, zero_division=0,
    )
    # Accuracy 看所有文章中答对的比例。Macro-F1 给每个类别相同的权重。
    scores = {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": report["macro avg"]["f1-score"],
        "correct": sum(int(a == b) for a, b in zip(y_true, y_pred)),
        "total": len(y_true),
    }
    path = metrics / "tfidf_lr_val.json"
    path.write_text(json.dumps(scores, indent=2), encoding="utf-8")

    # 每个类别一行，可以找出模型最不擅长的主题。
    details = []
    for i in labels:
        result = report[names[i]]
        details.append({
            "类别": names[i], "精确率": result["precision"], "召回率": result["recall"],
            "F1": result["f1-score"], "样本数": int(result["support"]),
        })
    write_table(metrics / "tfidf_lr_classes.csv", details)

    # 保留样本编号，以后能用它回查文章，也能和其他模型逐篇比较。
    records = [
        {"sample_id": row["sample_id"], "真实类别": row["category"],
         "预测类别": names[pred], "是否正确": "是" if row["label"] == pred else "否"}
        for row, pred in zip(val, y_pred)
    ]
    write_table(predictions / "tfidf_lr_val.csv", records)
    print(f"验证集 Accuracy = {scores['accuracy']:.2%}，Macro-F1 = {scores['macro_f1']:.4f}")


# 依次加载数据、训练模型、验证效果并保存模型。
# 输入：无需传参。内部加载 9,303 篇训练样本和 1,642 篇验证样本，仅在训练集上调用 fit。
# 输出：保存 checkpoints/tfidf_lr.joblib（流水线和类别名）、验证指标和逐篇预测。返回 None。
def main():
    # 复用之前划分好的训练集和验证集，不再随机划分，也不读取官方测试集。
    train, val = load_splits()
    train_texts, y_train = get_inputs(train)
    val_texts, y_val = get_inputs(val)
    names = {row["label"]: row["category"] for row in train}
    print(f"训练集 {len(train)} 篇，验证集 {len(val)} 篇")

    # fit 先用训练集建立词表、计算 IDF，再用得到的数字矩阵训练逻辑回归。
    model = build_model()
    model.fit(train_texts, y_train)
    print(f"词表大小 {len(model['tfidf'].vocabulary_)}")

    # predict 只使用训练时学到的词表和权重。验证集答案只在评分时使用。
    y_pred = model.predict(val_texts)
    evaluate(val, y_val, y_pred, names)

    # 连同词表和类别对照表一起保存，以后输入同样预处理过的词串即可预测。
    path = ROOT / "checkpoints" / "tfidf_lr.joblib"
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "label_names": names}, path)
    print(f"模型已保存到 {path}")


if __name__ == "__main__":
    main()
