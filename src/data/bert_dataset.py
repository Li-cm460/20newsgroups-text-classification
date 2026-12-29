"""用 BERT 分词器构建训练和验证加载器。"""
# N 是全部传入的文章数，B 是当前批的文章数，默认最多 8 篇。每篇保留 256 个位置，含特殊符号和填充。
import os

import torch
from torch.utils.data import DataLoader, TensorDataset

if __package__:
    from .split_data import ROOT, load_splits
else:
    from split_data import ROOT, load_splits

# 模型从 E 盘本地目录读取，缓存也留在项目内，避免重复下载。
os.environ.setdefault("HF_HOME", str(ROOT / "tmp" / "hf"))
from transformers import BertTokenizerFast

MODEL_DIR = ROOT / "pretrained_models" / "bert-base-uncased"
MAX_LEN = 256  # 已含 [CLS]、[SEP]，正文最多保留 254 个 WordPiece。
BATCH_SIZE = 8


# 功能：把清洗后的英文正文批量转换成 BERT 的三个输入张量和一个标签张量。
# 作用：沿用预训练模型的词表编号，保证每个词元都能查到正确的预训练向量。
# 输入：rows 是 N 篇样本的列表，使用其中的 text 和 label。tokenizer 是与预训练权重配套的分词器。
# 输出：返回 TensorDataset。前三项为词元编号、注意力掩码、句段编号，
#       形状都是 (N, 256)，第四项为标签 (N,)。
def make_dataset(rows, tokenizer):
    # 保留正文中的自然语言结构。类别名和 sample_id 仅用于评估，不送给模型。
    texts = [row["text"] for row in rows]
    encoded = tokenizer(
        texts,
        add_special_tokens=True,       # 自动在首尾加上 [CLS]、[SEP]
        max_length=MAX_LEN,
        truncation=True,              # 超长时截断正文，保留末尾的 [SEP]
        padding="max_length",         # 右侧用 [PAD] 补齐，方便观察固定形状
        return_token_type_ids=True,   # 单篇文章的句段编号全部为 0
        return_attention_mask=True,   # 有效位置为 1，填充位置为 0
        return_tensors="pt",          # 直接返回 PyTorch 张量
    )
    labels = torch.tensor([row["label"] for row in rows], dtype=torch.long)
    # N 是文章数，训练集 9303，验证集 1642。这里存放在 CPU 内存中。
    return TensorDataset(
        encoded["input_ids"],         # (N, 256)
        encoded["attention_mask"],    # (N, 256)
        encoded["token_type_ids"],    # (N, 256)
        labels,                       # (N,)，每篇文章有一个 0 至 19 的标签
    )


# 功能：读取已有的划分清单，创建训练和验证加载器，并返回分词器和验证样本。
# 作用：让 BERT 和前面的模型使用同一批文章，验证时按原顺序记录每篇预测。
# 输入：seed 控制训练样本打乱的顺序，batch_size 指定每批最多取几篇，默认 8。
# 输出：依次返回训练加载器 train_loader、验证加载器 val_loader、分词器 tokenizer 和验证样本列表 val。
#       从加载器取一批得到三个 (B, 256) 的整数张量和一个 (B,) 的标签张量。
def get_bert_loaders(seed=42, batch_size=BATCH_SIZE):
    train, val = load_splits()
    tokenizer = BertTokenizerFast.from_pretrained(str(MODEL_DIR), local_files_only=True)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(make_dataset(train, tokenizer), batch_size=batch_size,
                              shuffle=True, generator=generator)
    val_loader = DataLoader(make_dataset(val, tokenizer), batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, tokenizer, val
