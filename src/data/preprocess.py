"""只处理官方训练集。输出共享样本及三种文本表示，不在此处拟合词表。"""
# 直接运行：官方训练帖 → train_clean.jsonl。
#       每篇保留 text（BERT）、tokens（词级模型）、tfidf_text（基线）。
import csv
import html
import json
import re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

if __package__:
    from .load_data import ROOT, load_train
else:
    from load_data import ROOT, load_train


METADATA = ("headers", "footers", "quotes")
# 至少连续三行符合完整的 uuencode 行模式，避免误删普通的 MAX 或单独一行。
ENCODED = re.compile(r"(?m)^(?:M[ -\x60]{60}\r?\n){3,}")  # 识别成段的异常编码
EMAIL = re.compile(r"[\w.+-]+@[\w.-]+\.\w+")  # 识别电子邮箱
URL = re.compile(r"(?i)\b(?:https?://|www\.)\S+")
TOKEN = re.compile(r"[a-z0-9]+(?:[.-][a-z0-9]+)*(?:\+\+|#)?")
STOP = ENGLISH_STOP_WORDS - {"not", "no", "never", "nor", "cannot"}
stem = lru_cache(maxsize=50000)(PorterStemmer().stem)


# 清洗原始文本
# 输入：text 是一篇帖子的正文字符串，调用前已过滤邮件头、签名和引用。
# 输出：依次返回清洗后的字符串 body、删除的编码块数量 removed（整数）。
def clean_body(text):
    """保留大小写、标点和自然语言结构，移除编码块、邮箱和网址，供预训练模型使用。"""
    text, removed = ENCODED.subn(" ", text + "\n")
    text = html.unescape(text)
    text = URL.sub(" ", EMAIL.sub(" ", text))
    return " ".join(text.split()), removed

# 英文分词和缩写处理
# 输入：text 是清洗后的一篇英文正文，例如 "I can't go"。
# 输出：返回按原顺序排列的单词列表，例如 ["i", "can", "not", "go"]。
def tokenize(text):
    """仅对英文词级模型展开常见缩写，保留 PC、AI、C++ 和版本号等。"""
    text = text.lower().replace("’", "'")
    text = re.sub(r"\bcan't\b", "can not", text)
    text = re.sub(r"\bwon't\b", "will not", text)
    text = re.sub(r"\bcannot\b", "can not", text)
    text = re.sub(r"n't\b", " not", text)
    text = re.sub(r"'re\b", " are", text)
    text = re.sub(r"'ve\b", " have", text)
    text = re.sub(r"'ll\b", " will", text)
    text = re.sub(r"\bi'm\b", "i am", text)
    return TOKEN.findall(text)

# 去除停用词、提取词干
# 输入：tokens 是一篇帖子的单词列表，例如 ["the", "cats", "run"]。
# 输出：返回用空格连接的字符串，例如 "cat run"。这里还没有计算 TF-IDF 权重。
def baseline_text(tokens):
    """给 TF-IDF 准备词串。下游使用 tokenizer=str.split 保留技术词。"""
    return " ".join(stem(w) if w.isalpha() else w for w in tokens if w not in STOP)


# 作用：统一清洗、去重并分组，让各模型使用同一批样本。
# 输入：train 是 load_train(remove=METADATA) 读到的训练集对象，包含正文、标签和文件名。
# 输出：依次返回 rows（保留的样本字典列表）、excluded（排除记录列表）、stats（清洗统计字典）。
def preprocess(train):
    groups = defaultdict(list)
    excluded = []
    stats = Counter()
    for i, text in enumerate(train.data):
        label = int(train.target[i])
        sample_id = Path(train.filenames[i]).as_posix().split("/")[-2:]
        sample_id = "/".join(sample_id)  # 仅供追踪，不作为模型输入
        body, blocks = clean_body(text)
        stats["encoded_blocks_removed"] += blocks
        stats["posts_with_encoded_blocks"] += int(blocks > 0)
        tokens = tokenize(body)
        linear = baseline_text(tokens)
        if not linear:
            reason = "empty_after_metadata" if not text.strip() else (
                "empty_after_cleaning" if not body else
                "no_tokens" if not tokens else "only_stopwords"
            )
            excluded.append((i, sample_id, label, reason))
            continue
        row = dict(source_index=i, sample_id=sample_id, label=label,
                   category=train.target_names[label], text=body,
                   tokens=tokens, tfidf_text=linear)
        groups[body.casefold()].append(row)

    # 同一规范化正文若出现冲突标签，整组隔离；同标签重复仅保留首篇。
    rows = []
    split_groups = {}
    for group in groups.values():
        conflict = len({r["label"] for r in group}) > 1
        if conflict:
            stats["conflict_groups"] += 1
        else:
            first = group[0]
            # 不同原文若产生相同的基线词串，后续划分时也应留在同一侧。
            first["split_group"] = split_groups.setdefault(first["tfidf_text"], first["source_index"])
            rows.append(first)
        reason = "conflicting_labels" if conflict else "duplicate"
        for r in (group if conflict else group[1:]):
            excluded.append((r["source_index"], r["sample_id"], r["label"], reason))

    stats.update({"input": len(train.data), "kept": len(rows), "excluded": len(excluded),
                  "split_groups": len(split_groups)})
    assert len(rows) + len(excluded) == len(train.data)
    return rows, sorted(excluded), dict(stats)


# 作用：把内存中的三份清洗结果保存下来，供划分和复查使用。
# 输入：无需传参。内部读取本地官方训练集，再调用 preprocess。
# 输出：写出 train_clean.jsonl、train_excluded.csv 和 preprocess_summary.json，打印统计。返回 None。
def main():
    train = load_train(remove=METADATA)
    rows, excluded, stats = preprocess(train)
    processed = ROOT / "data" / "processed"
    metrics = ROOT / "results" / "metrics"
    for folder in (processed, metrics):
        folder.mkdir(parents=True, exist_ok=True)
    with (processed / "train_clean.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (processed / "train_excluded.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["source_index", "sample_id", "label", "reason"])
        writer.writerows(excluded)
    stats["reasons"] = dict(Counter(item[-1] for item in excluded))
    stats["class_counts"] = dict(Counter(r["category"] for r in rows))
    report = json.dumps(stats, ensure_ascii=False, indent=2)
    (metrics / "preprocess_summary.json").write_text(report, encoding="utf-8")
    print(report)
    print("输出目录", processed)


if __name__ == "__main__":
    main()
