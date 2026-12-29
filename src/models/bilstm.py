"""BiLSTM 分类器。B 是批内文章数，T 是补齐后的序列长度。"""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


# 双向 LSTM 为每个词生成上下文特征，再将整篇文章压缩成一个向量用于分类。
# 输入：创建时给词表大小等配置。使用时调用 model(ids, lengths)，传入词编号和每篇的有效词数。
# 输出：BiLSTM(...) 创建模型，model(...) 才返回形状为 (B, 20) 的分类得分。
class BiLSTM(nn.Module):
    # 功能：建立可训练的词嵌入、双向循环层、随机失活层和分类层。
    # 作用：让模型分别从文章两端读取信息，每个方向保留 hidden_size 个特征。
    # 输入：vocab_size 为词表大小，embed_dim 为词向量维数，hidden_size 为单个方向的隐藏维数。
    #       dropout 为丢弃概率，num_classes 为类别数，pad_id 为补齐编号。
    # 输出：初始化 self 上的各层。默认正反两向各 128 维，拼接后是 256 维。__init__ 本身返回 None。
    def __init__(self, vocab_size, embed_dim=128, hidden_size=128,
                 dropout=0.5, num_classes=20, pad_id=0):
        super().__init__()
        # 和 TextCNN 一样，从随机初始化的词向量开始学习，两个模型不共享权重。
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        nn.init.uniform_(self.embedding.weight, -0.1, 0.1)
        with torch.no_grad():
            self.embedding.weight[pad_id].zero_()

        self.lstm = nn.LSTM(
            input_size=embed_dim,      # 每个词的输入向量长度 E
            hidden_size=hidden_size,   # 单个方向的隐藏状态长度 H
            num_layers=1,              # 只堆一层，两个方向在同一层并行
            batch_first=True,          # 普通序列张量按 (批量, 时间, 特征) 排列
            bidirectional=True,        # 正向和反向各有一套独立的权重
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(2 * hidden_size, num_classes)

    # 功能：把词编号 ids (B, T) 和有效长度 lengths (B,) 转换为类别得分 (B, 20)。
    # 作用：用真实词序计算双向特征，跳过右侧补零。
    # 输入：ids 是词编号 (B, T)，本项目 T=384。
    #       lengths 是每篇的有效词数 (B,)，每个长度至少为 1。
    # 输出：返回 logits (B, 20)，每篇一行分类得分。每个词的双向特征 (B, T, 256) 只在内部用于池化。
    def forward(self, ids, lengths):
        # B 为当前批量大小，T 为补齐长度。常规批次 B=64，T=384。
        vectors = self.embedding(ids)                    # (B, T, 128)
        # 打包要求长度在 CPU 上。自动按长度排序，避免反向 LSTM 先读到大量 PAD。
        # 打包后只剩 N = sum(lengths) 个真实词，N 随批次变化。
        packed = pack_padded_sequence(vectors, lengths.cpu(), batch_first=True,
                                      enforce_sorted=False)

        # PyTorch 在内部逐词计算门和状态；每篇文章开始时 h 和 c 默认初始化为 0。
        # h_n、c_n 只保存两个方向结束时的状态，形状均为 (2, B, 128)。
        packed_out, _ = self.lstm(packed)
        # 恢复原始文章顺序和长度维。每个位置已经拼接了正反向的隐藏状态。
        output, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=ids.size(1))
        # output: (B, T, 256)，前 128 维为正向，后 128 维为反向。

        # 每篇文章独立判断哪些位置是 PAD，不能让补出的 0 压过真实的负数特征。
        positions = torch.arange(ids.size(1), device=ids.device)
        mask = positions[None, :] >= lengths.to(ids.device)[:, None]  # (B, T)
        valid = output.masked_fill(mask.unsqueeze(-1), -torch.inf)
        # 沿时间轴取最大值，每个特征都可以从不同词的位置取得最强响应。
        pooled = valid.amax(dim=1)                        # (B, 256)
        hidden = self.dropout(pooled)                     # (B, 256)
        logits = self.fc(hidden)                          # (B, 20)，直接交给交叉熵

        return logits
