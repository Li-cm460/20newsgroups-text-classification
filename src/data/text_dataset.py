"""使用训练词表构建 TextCNN 和 BiLSTM 的整数序列。"""
# 读形状时，N 是这份数据的总篇数，B 是当前批的篇数，默认最多 64 篇。384 是每篇保留的词位置数。
from collections import Counter

import torch
from torch.utils.data import DataLoader, TensorDataset

if __package__:
    from .split_data import load_splits
else:
    from split_data import load_splits


# 0 只用于补齐，1 代表词表里没见过的词，真正的单词从 2 开始编号。
PAD_ID, UNK_ID = 0, 1
MAX_LEN = 384
BATCH_SIZE = 64
MIN_FREQ = 2

# 	建立词表
# 只统计训练集的词频，避免验证集影响词表。
# 输入：train 是训练样本列表，读取每篇 tokens 的前 384 个词，统计出现次数。
# 输出：返回 vocab 字典，把词映射到整数编号。本次共 28,156 项，含填充符 0 和未知词 1。
def build_vocab(train):
    counts = Counter()
    for row in train:
        # 使用保留词序的 tokens，不使用逻辑回归的词干串 tfidf_text。
        counts.update(row["tokens"][:MAX_LEN])

    vocab = {"<PAD>": PAD_ID, "<UNK>": UNK_ID}
    for word, count in counts.most_common():
        # 这里统计的是总出现次数，与 TF-IDF 统计文档数的 min_df 不同。
        if count >= MIN_FREQ:
            vocab[word] = len(vocab)
    return vocab


# 给每篇文章中的单词编号、截断和补齐
# 按原顺序查词表，长文章截断，短文章在右边补 0。
# 输入：tokens 是一篇文章的单词列表，vocab 是训练集建立的词到编号的字典。
# 输出：返回 ids（补齐到 384 个编号的列表）和 length（截断后、补零前的词数）。
#       例如 3 个词补 381 个零，length 仍为 3。
def encode(tokens, vocab):
    ids = [vocab.get(word, UNK_ID) for word in tokens[:MAX_LEN]]
    # 在补齐前记下有效长度，后面 BiLSTM 可以据此跳过填充部分。
    length = len(ids)
    ids.extend([PAD_ID] * (MAX_LEN - length))
    return ids, length


# 构建PyTorch数据集
# 将所有文章打包成三个张量，按下标可以同时取出一篇文章的编号、长度和标签。
# 输入：rows 是 N 篇文章的列表，vocab 是训练词表。训练集和验证集共用这份词表。
# 输出：返回 TensorDataset，内部依次存词编号 (N, 384)、有效长度 (N,) 和类别标签 (N,) 三个整数张量。
def make_dataset(rows, vocab):
    sequences, lengths, labels = [], [], []
    for row in rows:
        ids, length = encode(row["tokens"], vocab)
        sequences.append(ids)
        lengths.append(length)
        labels.append(row["label"])

    # Embedding 的输入和交叉熵的类别标签都用整数，不能把词编号当作连续权重。
    return TensorDataset(
        torch.tensor(sequences, dtype=torch.long),
        torch.tensor(lengths, dtype=torch.long),
        torch.tensor(labels, dtype=torch.long),
    )


# 创建训练和验证数据加载器
# 复用固定划分，训练时按批打乱文章顺序，验证时保持顺序以便追踪错例。
# 输入：batch_size 控制一批最多取几篇，seed 控制训练集打乱的顺序。
# 输出：依次返回 train_loader、val_loader 两个按批取数据的加载器，以及词表字典 vocab。
#       从任一加载器取一批，才会得到 ids (B, 384)、lengths (B,)、labels (B,)。
def get_loaders(batch_size=BATCH_SIZE, seed=42):
    train, val = load_splits()
    vocab = build_vocab(train)
    # 固定打乱顺序的随机种子，不会改变每篇文章内部的词序。
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(make_dataset(train, vocab), batch_size=batch_size,
                              shuffle=True, generator=generator)
    val_loader = DataLoader(make_dataset(val, vocab), batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, vocab
