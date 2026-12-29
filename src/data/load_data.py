"""从本地缓存读取官方 20 Newsgroups 训练集。"""
from pathlib import Path

from sklearn.datasets import fetch_20newsgroups

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "20newsgroups"


# 作用：按原顺序读取官方训练集，便于把每篇文章与它的标签对齐。
# 输入：remove 是要过滤的部分，默认空元组 () 保留原文，可指定 headers、footers、quotes。
# 输出：返回数据对象 train。train.data 包含 11,314 篇帖子，train.target 是对应的标签编号。
#       train.filenames 记录文件名，train.target_names 列出 20 个类别名。
def load_train(remove=()):
    """默认保留原文。传入 remove 可以在读取时过滤指定部分。"""
    return fetch_20newsgroups(
        data_home=str(DATA_DIR),
        subset="train",
        shuffle=False,
        remove=remove,
        download_if_missing=False,
    )
