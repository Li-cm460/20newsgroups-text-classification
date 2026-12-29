"""按类别分层、按 split_group 整组划分。仅使用清洗后的官方训练集。"""
# 直接运行：train_clean.jsonl → 划分清单 split.csv。后面各模型通过 load_splits() 读取同一份划分。
import csv
import json
import random
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data" / "processed" / "train_clean.jsonl"
SPLITS = ROOT / "data" / "splits"
METRICS = ROOT / "results" / "metrics"
SEED = 42
VAL_RATIO = 0.15

# 读取清洗后的数据
# 输入：无需传参。内部逐行读取 data/processed/train_clean.jsonl。
# 输出：返回样本列表 rows，每个元素是一个字典，代表一篇保留的帖子。
def read_rows():
    with SOURCE.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

# 核心数据集划分算法
# 输入：rows 是清洗后的样本列表，每篇都带有 sample_id、类别和 split_group。
# 输出：返回字典 mapping。用 mapping[样本编号] 就能查到 "train" 或 "val"，同组文章去同一边。
def make_split(rows):
    rng = random.Random(SEED)
    counts = Counter(r["category"] for r in rows)
    # 先向下取整，再按小数部分从大到小补足总名额。
    target = round(len(rows) * VAL_RATIO)
    quota = {c: int(n * VAL_RATIO) for c, n in counts.items()}
    order = sorted(counts, key=lambda c: (quota[c] - counts[c] * VAL_RATIO, c))
    for c in order[:target - sum(quota.values())]:
        quota[c] += 1

    groups = defaultdict(list)
    for row in rows:
        groups[row["split_group"]].append(row)

    # 多篇组成的组可能包含不同类别。先整组抽取，再用单篇组补齐各类名额。
    val_ids = set()
    singles = defaultdict(list)
    for group_id in sorted(groups):
        group = groups[group_id]
        if len(group) == 1:
            row = group[0]
            singles[row["category"]].append(row["sample_id"])
            continue
        needed = Counter(r["category"] for r in group)
        if rng.random() < VAL_RATIO and all(needed[c] <= quota[c] for c in needed):
            val_ids.update(r["sample_id"] for r in group)
            for c, n in needed.items():
                quota[c] -= n

    for c in sorted(counts):
        if quota[c] > len(singles[c]):
            raise ValueError(f"{c} 单篇组不足，无法满足分层名额，请检查分组")
        val_ids.update(rng.sample(singles[c], quota[c]))
    return {r["sample_id"]: "val" if r["sample_id"] in val_ids else "train" for r in rows}


# 检查数据划分是否正确
# 输入：rows 是所有保留的样本，mapping 指明每篇属于训练集还是验证集。
# 输出：检查通过后依次返回 train、val 两个样本列表。若跨集合重复、缺类或数量异常，抛出 ValueError。
def check_split(rows, mapping):
    ids = {r["sample_id"] for r in rows}
    if len(ids) != len(rows) or ids != set(mapping) or set(mapping.values()) != {"train", "val"}:
        raise ValueError("样本编号重复、缺失或划分标记异常")
    train = [r for r in rows if mapping[r["sample_id"]] == "train"]
    val = [r for r in rows if mapping[r["sample_id"]] == "val"]
    if len(val) != round(len(rows) * VAL_RATIO):
        raise ValueError("验证集数量异常")
    for key in ("sample_id", "split_group", "text", "tfidf_text"):
        left = {r[key] for r in train}
        if any(r[key] in left for r in val):
            raise ValueError(f"发现跨集合重复 {key}")
    if {r["label"] for r in train} != set(range(20)) or {r["label"] for r in val} != set(range(20)):
        raise ValueError("训练集或验证集未覆盖全部 20 类")
    return train, val


# 	供后续模型直接加载划分结果
# 输入：无需传参。读取 train_clean.jsonl、split.csv 及记录文件版本的 split_info.json。
# 输出：返回 train（9,303 篇）和 val（1,642 篇）。它们都是字典组成的列表，尚未转成张量。
def load_splits():
    """供后续模型复用已保存的划分，返回训练和验证两份样本列表。"""
    meta = json.loads((SPLITS / "split_info.json").read_text(encoding="utf-8"))
    if sha256(SOURCE.read_bytes()).hexdigest() != meta["source_sha256"]:
        raise ValueError("清洗数据发生变化，请重新核对划分")
    with (SPLITS / "split.csv").open(encoding="utf-8-sig", newline="") as f:
        mapping = {r["sample_id"]: r["split"] for r in csv.DictReader(f)}
    return check_split(read_rows(), mapping)


# 保存统计表和划分清单
# 输入：path 是目标 CSV 路径，records 是非空的字典列表，每个字典代表一行。
# 输出：用第一行的键作列名，将全部记录写入 path。返回 None。
def write_table(path, records):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


# 作用：固定一次划分，保证不同模型的验证成绩可以直接比较。
# 输入：无需传参。内部读取清洗后的样本，按随机种子 42 和验证比例 15% 划分。
# 输出：保存 split.csv、split_info.json 和 split_class_counts.csv，打印检查结果。返回 None。
def main():
    rows = read_rows()
    mapping = make_split(rows)
    train, val = check_split(rows, mapping)
    a = Counter(r["category"] for r in train)
    b = Counter(r["category"] for r in val)
    stats = [{"类别": c, "总数": a[c] + b[c], "训练集": a[c], "验证集": b[c],
              "验证占比(%)": round(100 * b[c] / (a[c] + b[c]), 2)} for c in sorted(a)]
    manifest = [{"sample_id": r["sample_id"], "split_group": r["split_group"],
                 "label": r["label"], "split": mapping[r["sample_id"]]} for r in rows]
    meta = {"seed": SEED, "validation_ratio": VAL_RATIO, "train": len(train), "val": len(val),
            "source_sha256": sha256(SOURCE.read_bytes()).hexdigest()}
    SPLITS.mkdir(parents=True, exist_ok=True)
    METRICS.mkdir(parents=True, exist_ok=True)
    write_table(SPLITS / "split.csv", manifest)
    write_table(METRICS / "split_class_counts.csv", stats)
    (SPLITS / "split_info.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"训练集 {len(train)} 篇，验证集 {len(val)} 篇，均覆盖 20 类")
    print("样本编号、分组、正文及基线词串的跨集合重复检查通过")


if __name__ == "__main__":
    main()
