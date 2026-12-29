"""读取保存的预测表，计算测试指标并重画所有图片。单独运行不会再调用任何模型。"""
# 直接运行：test_predictions.csv 和 test_run.json → 重新统计五个模型的测试成绩并生成图表。无需重跑模型。
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from src.data.split_data import write_table

METRICS = ROOT / "results" / "metrics"
PREDICTIONS = ROOT / "results" / "predictions" / "test_predictions.csv"
TITLES = {"tfidf_lr": "TF-IDF + LR", "textcnn": "TextCNN", "bilstm": "BiLSTM",
          "bert": "BERT", "textcnn_kd": "蒸馏 TextCNN"}


# 功能：读回每篇文章的真实类别和五个预测类别，将名字还原为 0 到 19 的编号。
# 作用：按同一行比较模型，并检查是否缺行、重复或错位。
# 输入：无需传参。内部读取已保存的逐篇测试预测表和运行信息，检查编号和行顺序。
# 输出：依次返回运行信息 run、真实编号 actual (7532,)、各模型的预测字典 predicted 和筛选标记 keep。
#       keep 的形状为 (7532,)，True 表示该篇也计入补充统计。主成绩使用全部样本。
def read_predictions():
    run = json.loads((METRICS / "test_run.json").read_text(encoding="utf-8"))
    with PREDICTIONS.open(encoding="utf-8-sig", newline="") as f:
        records = list(csv.DictReader(f))
    if len(records) != run["count"] or len({r["sample_id"] for r in records}) != len(records):
        raise ValueError("预测表缺行或样本编号重复。")
    if any(int(r["source_index"]) != i for i, r in enumerate(records)):
        raise ValueError("预测表已被重新排序，请检查原始结果。")

    lookup = {name: i for i, name in enumerate(run["names"])}
    actual = np.array([lookup[r["真实类别"]] for r in records])
    predicted = {k: np.array([lookup[r[k]] for r in records]) for k in TITLES}
    # 这个布尔数组只用于补充统计，主表会使用全部样本。
    keep = np.array([r["补充统计"] == "保留" for r in records])
    return run, actual, predicted, keep


# 功能：根据整份预测计算 Accuracy、Macro-F1 和每类的精确率、召回率、F1。
# 作用：每个类别各占 1/20，避免直接平均各批次的 F1 或给大类别更多权重。
# 输入：actual 和 pred 分别是真实和预测编号的一维数组，长度都等于本次评分篇数。
#       names 是按编号排列的 20 个类名。
# 输出：返回整体指标字典 summary 和逐类记录列表 classes。前者包含准确率和 Macro-F1，后者每类一行。
def score(actual, pred, names):
    # 对类别 i：精确率 = 预测为 i 且答对的篇数 / 所有预测为 i 的篇数
    #             召回率 = 真实为 i 且答对的篇数 / 所有真实为 i 的篇数
    #             F1 = 2 × 精确率 × 召回率 / (精确率 + 召回率)
    precision, recall, f1, support = precision_recall_fscore_support(
        actual, pred, labels=np.arange(len(names)), average=None, zero_division=0)
    summary = {"篇数": len(actual), "正确数": int((actual == pred).sum()),
               "Accuracy": accuracy_score(actual, pred), "Macro-F1": float(f1.mean())}
    classes = [{"类别": name, "篇数": int(support[i]), "精确率": precision[i],
                "召回率": recall[i], "F1": f1[i]} for i, name in enumerate(names)]
    return summary, classes


# 功能：找出每个模型最常见的五种错误方向，例如 A 类被误判成 B 类。
# 作用：让混淆矩阵中的深色错格可以直接按篇数核对，不把 B → A 的错误混进来。
# 输入：matrix 是 (20, 20) 的混淆矩阵，names 是类别名列表，title 是模型显示名。
# 输出：返回最多 5 条误判记录，每条包含真实类别、误判去向、篇数及该错误在真实类别中的占比。
def top_errors(matrix, names, title):
    errors = matrix.copy()
    np.fill_diagonal(errors, 0)  # 对角线全是正确预测，暂时去掉
    positions = np.argsort(-errors.ravel(), kind="stable")[:5]
    records = []
    for pos in positions:
        i, j = np.unravel_index(pos, errors.shape)
        if errors[i, j] > 0:
            records.append({"模型": title, "真实类别": names[i], "误判为": names[j],
                            "误判篇数": errors[i, j], "该类总数": matrix[i].sum(),
                            "占该类比例": errors[i, j] / matrix[i].sum()})
    return records


# 功能：逐篇对照普通和蒸馏 TextCNN，统计同时正确、纠正、退步、同时错误的数量。
# 作用：拆解净增的正确篇数，说明蒸馏可能在纠正一些错误的同时引入另一些错误。
# 输入：actual 是真实编号数组，predicted 是各模型的预测字典。
#       这里用普通 TextCNN、蒸馏学生和 BERT 三列。
# 输出：返回各种对错组合的篇数字典 counts，并保存 test_distillation.csv、打印净增答对篇数。
def compare_students(actual, predicted):
    before = predicted["textcnn"] == actual     # (7532,) 的布尔数组，True 代表答对
    after = predicted["textcnn_kd"] == actual
    changes = {"都答对": before & after, "蒸馏后答对": ~before & after,
               "蒸馏后答错": before & ~after, "都答错": ~before & ~after}
    counts = {name: int(mask.sum()) for name, mask in changes.items()}
    # 再按 BERT 的对错拆分两组变化。教师只在此处作对照，没有给学生提供测试答案。
    teacher = predicted["bert"] == actual
    for group in ["蒸馏后答对", "蒸馏后答错"]:
        counts[group + "且教师对"] = int((changes[group] & teacher).sum())
        counts[group + "且教师错"] = int((changes[group] & ~teacher).sum())
    write_table(METRICS / "test_distillation.csv", [counts])
    print("蒸馏前后逐篇对照", counts, "净增", int(after.sum() - before.sum()))
    return counts


# 功能：生成主对比表、各类明细、常见错误、补充对照表，以及对应图形。
# 作用：集中管理评分口径，所有报告中的数字和图片都来自同一份已保存预测。
# 输入：无需传参。调用 read_predictions() 取得真实编号、各模型预测、运行信息和补充统计标记。
# 输出：保存总体对比、逐类成绩、常见误判、子集成绩和蒸馏对照共五张 CSV 表及混淆矩阵数据，再生成九张图。返回 None。
def analyze():
    run, actual, predicted, keep = read_predictions()
    names = run["names"]
    summary, classes, errors, subset = [], [], [], []
    matrices = {}
    for key, title in TITLES.items():
        pred = predicted[key]
        info = run["models"][key]
        overall, details = score(actual, pred, names)
        summary.append({
            "模型": title, **overall, "参数量": info["parameters"],
            "文件大小(MiB)": info["bytes"] / (1024 ** 2), "设备": info["device"],
            "前向总秒数": info["seconds"], "平均毫秒/篇": info["seconds"] * 1000 / len(actual),
        })
        classes.extend({"模型": title, **row} for row in details)
        # 行对应真实类别，列对应预测类别。主对角线之和应等于答对总篇数。
        matrix = confusion_matrix(actual, pred, labels=np.arange(len(names)))
        if matrix.sum() != len(actual) or matrix.trace() != overall["正确数"]:
            raise ValueError(f"{title} 的混淆矩阵与总表不一致。")
        matrices[key] = matrix
        errors.extend(top_errors(matrix, names, title))

        # 补充统计只在原预测表里筛行，无需再次推理，也不会影响主表名次。
        extra, _ = score(actual[keep], pred[keep], names)
        subset.append({"模型": title, **extra})
        print(f"{title:15s}  答对 {overall['正确数']}/{len(actual)}  "
              f"Accuracy {overall['Accuracy']:.2%}  Macro-F1 {overall['Macro-F1']:.4f}")

    write_table(METRICS / "test_comparison.csv", summary)
    write_table(METRICS / "test_classes.csv", classes)
    write_table(METRICS / "test_top_errors.csv", errors)
    write_table(METRICS / "test_subset.csv", subset)
    compare_students(actual, predicted)
    # 混淆矩阵仅含分类计数。仓库无需包含任何帖子正文也能重画全部测试图。
    (METRICS / "test_confusions.json").write_text(
        json.dumps({key: matrix.tolist() for key, matrix in matrices.items()}), encoding="utf-8")

    # 绘图代码单独放在一个文件里。想理解评分时只看上面的逻辑即可。
    from src.evaluation.plot_test import draw_all
    draw_all()


if __name__ == "__main__":
    analyze()
