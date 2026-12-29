"""TextCNN 分类器。B 是当前批的文章数。"""
import torch
from torch import nn


# 输入一批文章的词编号，提取局部词序特征，输出各个主题的分类得分。
# 输入：创建时给词表大小等配置。使用时调用 model(ids, lengths)，传入一批文章的词编号和有效长度。
# 输出：TextCNN(...) 创建模型，model(...) 才返回每篇文章的 20 个得分。
class TextCNN(nn.Module):
    # 功能：创建词嵌入、三组卷积、Dropout 和分类层。
    # 作用：在训练开始前一次性建立可学习的参数，所有批次共用同一套权重。
    # 输入：vocab_size 为词表大小，embed_dim 为每个词的向量维数，filters 为每种宽度的卷积核个数。
    #       kernels 指定窗口宽度，dropout 为丢弃概率，num_classes 为类别数，pad_id 为补齐编号。
    # 输出：初始化 self 上的各层。默认三路各 100 个特征，分类层接收 300 个特征。
    #       __init__ 本身返回 None。
    def __init__(self, vocab_size, embed_dim=128, filters=100, kernels=(3, 4, 5),
                 dropout=0.5, num_classes=20, pad_id=0):
        super().__init__()
        # 每个词对应一行向量，0 号行专门留给右侧填充，不参与梯度更新。
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        nn.init.uniform_(self.embedding.weight, -0.1, 0.1)
        with torch.no_grad():
            self.embedding.weight[pad_id].zero_()

        # 三组卷积并行读取同一篇文章，每组学习 100 种不同的局部特征。
        # ModuleList 让 PyTorch 能找到列表里的参数，一起训练、保存和移到 GPU。
        self.convs = nn.ModuleList([
            nn.Conv1d(in_channels=embed_dim, out_channels=filters, kernel_size=k)
            for k in kernels
        ])
        self.dropout = nn.Dropout(dropout)
        # 每组池化后贡献 100 个数，三组拼接后用 300 个数预测 20 个类别。
        self.fc = nn.Linear(filters * len(kernels), num_classes)

    # 功能：对一组卷积的输出做最大池化，形状从 (B, 100, 窗口数) 变成 (B, 100)。
    # 作用：让每个卷积核只保留最强的有效响应，避免补齐部分影响分类。
    # 输入：features 是一支卷积激活后的结果 (B, 100, 窗口数)，lengths 是有效词数 (B,)，k 是窗口宽度。
    # 输出：返回 (B, 100) 张量。每篇文章的每个卷积核只留下一个最大值。
    @staticmethod
    def max_pool(features, lengths, k):
        # 比如文章只有 38 个词，宽度为 3 的有效窗口只有 38 - 3 + 1 = 36 个。
        # 不足 k 个词时保留第一个带填充的窗口，避免丢掉整篇短文。
        valid = (lengths - k + 1).clamp(min=1)
        starts = torch.arange(features.size(2), device=features.device)
        # (1, 窗口数) 与 (B, 1) 比较，得到每篇文章各自需要忽略的位置。
        ignore = starts[None, :] >= valid[:, None]
        # 增加通道维，100 个卷积核共用同一份位置标记。负无穷不会赢得最大值。
        masked = features.masked_fill(ignore[:, None, :], -torch.inf)
        return masked.amax(dim=2)

    # 功能：按顺序执行一次前向传播。B 是当前批次的文章数，通常为 64。
    # 作用：把 ids (B, 384) 和 lengths (B,) 转成 logits (B, 20)，用于算损失或预测。
    # 输入：ids 是词编号 (B, 384)，lengths 是每篇的有效词数 (B,)。
    # 输出：返回原始得分 logits (B, 20)。
    #       例如 64 篇得到 64 行、20 列，对每行取最大值的下标就是预测类别。
    def forward(self, ids, lengths):
        # 1. 查表，每个词编号换成一个 128 维向量。
        vectors = self.embedding(ids)                      # (B, 384, 128)
        # 2. Conv1d 要求通道在前、长度在后。交换两根轴，不改变文章中的词序。
        x = vectors.transpose(1, 2)                        # (B, 128, 384)

        # 3. 三个分支的输入都是 x。步长为 1，不额外补边，输出长度为 384 - k + 1。
        branches = []
        for conv in self.convs:
            k = conv.kernel_size[0]
            scores = conv(x)                               # (B, 100, 382/381/380)
            features = torch.relu(scores)                  # 负数变成 0，形状不变
            pooled = self.max_pool(features, lengths, k)   # (B, 100)
            branches.append(pooled)

        # 4. 按特征维拼接，文章数量不变。训练时 Dropout 随机屏蔽部分特征。
        joined = torch.cat(branches, dim=1)                # (B, 300)
        hidden = self.dropout(joined)                      # (B, 300)
        # 5. 输出原始得分。CrossEntropyLoss 内部处理归一化，训练前不用手写 softmax。
        logits = self.fc(hidden)                           # (B, 20)
        return logits
