"""第 1 步：冻结微调后的 BERT，只给训练集打分一次。可在 PyCharm 直接运行。"""
# 直接运行：微调后的 BERT 和 9,303 篇训练帖 → data/processed/bert_train_logits.pt，交给学生训练脚本。
import sys
from hashlib import sha256
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from src.data.split_data import SOURCE, load_splits

# 必须使用已经学过 20 分类的 BERT。原始预训练目录里没有训练好的分类头。
TEACHER = ROOT / "checkpoints" / "bert_best"
CACHE = ROOT / "data" / "processed" / "bert_train_logits.pt"


# 功能：记录教师权重、配置、分词器和清洗数据的内容摘要。
# 作用：学生训练前核对版本，避免更换教师或正文后误用之前的得分。
# 输入：无需传参。内部读取清洗数据、教师模型权重、配置和分词器文件的内容。
# 输出：返回一个 64 个字符的摘要字符串，学生训练时用它检查缓存是否仍匹配这些文件。
def source_fingerprint():
    digest = sha256()
    for path in [SOURCE, TEACHER / "model.safetensors", TEACHER / "config.json",
                 TEACHER / "tokenizer.json", TEACHER / "tokenizer_config.json",
                 TEACHER / "special_tokens_map.json", TEACHER / "vocab.txt"]:
        with path.open("rb") as file:
            # 分块读取，避免把几百 MB 的权重一次性读入内存。
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


# 功能：分批预测训练文章，返回每篇文章的 20 个原始分数，形状 (9303, 20)。
# 作用：提前保存教师知识，后面每轮训练 TextCNN 都不必再运行 BERT。
# 输入：model 是已微调的 BERT，loader 按顺序提供训练批次，device 指定 CPU 或 GPU。
# 输出：返回 CPU 上的浮点张量 (9303, 20)。每行是同一篇文章的 20 个原始分数，尚未转成概率。
@torch.no_grad()
def collect_logits(model, loader, device):
    model.eval()                       # 关闭 Dropout，让预测稳定
    model.requires_grad_(False)        # 冻结所有教师参数
    batches = []
    for step, (ids, mask, segments, _) in enumerate(loader, start=1):
        # _ 是真实标签。教师推理只读取文本的三个输入，不需要答案。
        output = model(
            input_ids=ids.to(device),             # (8, 256)
            attention_mask=mask.to(device),       # (8, 256)
            token_type_ids=segments.to(device),   # (8, 256)
        )
        # 保留 20 个分数，不做 argmax，也不提前除以温度。最后一批有 7 篇。
        batches.append(output.logits.float().cpu())  # (B, 20)
        if step == 1 or step % 200 == 0:
            print(f"教师预测 {step}/{len(loader)} 批，输出 {tuple(output.logits.shape)}", flush=True)
    return torch.cat(batches, dim=0)   # 沿文章维拼接，列仍是 20 个类别


# 功能：加载本地教师和训练集，检查标签编号并将得分与样本编号一起保存。
# 作用：为两个使用不同分词器、不同批量大小的模型建立逐篇对应关系。
# 输入：无需传参。内部读取训练样本、checkpoints/bert_best 下的教师权重和分词器。
# 输出：保存 bert_train_logits.pt，含样本编号、得分矩阵、类别名和版本等信息。返回 None。
def main():
    # 学生脚本只需要缓存路径和版本检查，因此把 BERT 的导入留在此处。
    from src.data.bert_dataset import BATCH_SIZE, MAX_LEN, make_dataset
    from transformers import BertForSequenceClassification, BertTokenizerFast

    train, _ = load_splits()  # 只把训练文章送进教师，验证集留给学生独立评分
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = BertTokenizerFast.from_pretrained(str(TEACHER), local_files_only=True)
    model = BertForSequenceClassification.from_pretrained(str(TEACHER), local_files_only=True)
    names = {row["label"]: row["category"] for row in train}
    if model.config.id2label != names:
        raise ValueError("教师类别列与当前数据的编号不一致，请核对 bert_best。")

    # 不打乱顺序：第 i 行输出必须对应 train[i]。不能直接使用 shuffle=True 的训练加载器。
    loader = DataLoader(make_dataset(train, tokenizer), batch_size=BATCH_SIZE, shuffle=False)
    print("教师设备", device, "训练文章数", len(train))
    logits = collect_logits(model.to(device), loader, device)
    if logits.shape != (len(train), len(names)) or not torch.isfinite(logits).all():
        raise ValueError("教师得分形状或数值异常，停止写入。")
    cache = {
        "sample_ids": [row["sample_id"] for row in train],
        "logits": logits,
        "label_names": names,
        "source_fingerprint": source_fingerprint(),
        "teacher_max_len": MAX_LEN,
    }
    # 先写临时文件，写完后再替换，避免中断时留下半份缓存。
    pending = CACHE.with_suffix(".pt.tmp")
    torch.save(cache, pending)
    pending.replace(CACHE)
    print("已保存", tuple(logits.shape), CACHE)


if __name__ == "__main__":
    main()
