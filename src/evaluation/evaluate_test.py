"""五个已定型模型的最终测试。直接运行一次即可，之后看图请运行 analyze_test.py。"""
# 直接运行：五份已训练的模型和官方测试集 → 逐篇预测、耗时、指标和图表。
# N 是传入的总篇数（含 128 篇验证预热样本），B 是当前批的篇数，最多 32。最终只统计 7,532 篇测试帖。
import json
import os
import sys
from collections import Counter
from hashlib import file_digest
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import torch
from sklearn.datasets import fetch_20newsgroups

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HOME", str(ROOT / "tmp" / "hf"))

from src.data import bert_dataset, text_dataset
from src.data.load_data import DATA_DIR
from src.data.preprocess import METADATA, baseline_text, clean_body, tokenize
from src.data.split_data import load_splits, write_table
from src.models.bilstm import BiLSTM
from src.models.textcnn import TextCNN
from src.evaluation.analyze_test import METRICS, PREDICTIONS, analyze

CHECKPOINTS = ROOT / "checkpoints"
BATCH = 32                    # 测试时统一每批 32 篇，训练时各自的批量大小不变
WARMUP = 4 * BATCH            # 先用 4 批验证文章预热，不参与计时或测试评分


# 功能：标记清洗后缺少有效词、与训练或验证集重合的文章。
# 作用：主结果仍保留全部官方样本。标记只用来做补充分析，不参与模型预测。
# 输入：rows 是测试样本列表，known 是训练集与验证集合并后的列表，用来查重。
# 输出：直接在 rows 的每个字典中新增 flag 字段，例如“正文重合”或“保留”。不删除样本，返回 None。
def mark_samples(rows, known):
    seen_ids = {r["sample_id"] for r in known}
    seen_text = {r["text"].casefold() for r in known}
    seen_linear = {r["tfidf_text"] for r in known}
    for row in rows:
        if row["sample_id"] in seen_ids:
            raise ValueError("同一篇原始文章出现在两个集合中，请检查数据来源。")
        if not row["tokens"]:
            flag = "无可用词"
        elif not row["tfidf_text"]:
            flag = "仅停用词"
        elif row["text"].casefold() in seen_text:
            flag = "正文重合"
        elif row["tfidf_text"] in seen_linear:
            flag = "基线词串重合"
        else:
            flag = "保留"
        row["flag"] = flag


# 功能：读取官方按日期划分的测试集，按原顺序生成三种输入。
# 作用：复用训练时的清洗规则，但不依据标签去重或删样本，确保五个模型答同一套题。
# 输入：known 是训练和验证样本组成的列表。另从本地缓存读取官方测试集。
# 输出：返回 rows（按原顺序清洗并标记的 7,532 篇测试帖）和 names（类别编号到类别名的字典）。
def load_test(known):
    test = fetch_20newsgroups(
        data_home=str(DATA_DIR), subset="test", shuffle=False,
        remove=METADATA, download_if_missing=False,  # 去掉邮件头、签名和引用
    )
    names = dict(enumerate(test.target_names))
    if len(test.data) != 7532 or len(names) != 20:
        raise ValueError("数据量与官方 20 Newsgroups 测试集不符。")

    rows = []
    for i, raw in enumerate(test.data):
        body, _ = clean_body(raw)
        words = tokenize(body)
        # 文件路径含主题名！它只用于查找错例，绝不能拼进正文或词表。
        sample_id = "/".join(Path(test.filenames[i]).parts[-2:])
        rows.append(dict(source_index=i, sample_id=sample_id, label=int(test.target[i]),
                         text=body, tokens=words, tfidf_text=baseline_text(words)))
    if len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("官方测试样本编号有重复。")
    mark_samples(rows, known)
    print("测试集标记（互斥）", dict(Counter(r["flag"] for r in rows)), flush=True)
    return rows, names


# 功能：先预热，再分批取得全部测试分数，返回 (7532, 20) 和整轮前向耗时。
# 作用：统一计时起止点。编码、加载模型、预热和统计成绩均在计时区间之外。
# 输入：forward 是传入切片就能预测一批的函数，count 是正式测试篇数，device 是计算设备。
# 输出：返回 scores 浮点数组 (count, 20) 和前向总耗时 seconds（秒）。预热样本不进入得分和计时。
def timed_scores(forward, count, device):
    # 输入的前 WARMUP 行来自验证集，之后才是测试集。这里不把预热结果存进列表。
    for start in range(0, WARMUP, BATCH):
        forward(slice(start, start + BATCH))

    # CUDA 异步执行。计时前后都等 GPU 完成，避免只测到 CPU 发出指令的时间。
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start_time = perf_counter()
    outputs = []
    for start in range(WARMUP, WARMUP + count, BATCH):
        outputs.append(forward(slice(start, start + BATCH)))  # 最后一批保留 12 篇
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    seconds = perf_counter() - start_time

    # 统一成 NumPy 矩阵，后面五个模型都按行取最大值。这里不再调用模型。
    if torch.is_tensor(outputs[0]):
        scores = torch.cat(outputs, dim=0).cpu().numpy()
    else:
        scores = np.concatenate(outputs, axis=0)
    if scores.shape != (count, 20) or not np.isfinite(scores).all():
        raise ValueError("分类得分中有缺行、缺列或异常值。")
    return scores, seconds


# 功能：从保存的流水线中取出词表、IDF 和线性分类器，计算每篇文章的 20 个得分。
# 作用：仅调用 transform，测试集里的新词不会改变训练得到的 23660 列特征。
# 输入：path 是基线模型文件路径，rows 是预热和测试样本，names 是用于核对类别顺序的编号到类名的字典。
# 输出：依次返回测试得分数组 (7532, 20)、前向总秒数和逻辑回归参数总数（系数与偏置）。
def predict_lr(path, rows, names):
    saved = joblib.load(path)
    model = saved["model"]
    lr = model["lr"]
    if saved["label_names"] != names or not np.array_equal(lr.classes_, np.arange(20)):
        raise ValueError("逻辑回归的类别顺序不一致。")
    # 空词串对应全零向量，此时逻辑回归依靠截距给出预测。
    features = model["tfidf"].transform([r["tfidf_text"] for r in rows])

    # 功能：取出当前批次，计算 X @ W.T + b。作用：与神经网络一样返回原始分数。
    # 输入：batch 是本批的行切片，例如 slice(0, 32)，
    #       用它从外层 features 中取出 (B, 23660) 的稀疏特征。
    # 输出：返回形状为 (B, 20) 的 NumPy 得分数组，尚未挑选最高分类别。
    def forward(batch):
        return lr.decision_function(features[batch])  # (B, 23660) → (B, 20)

    scores, seconds = timed_scores(forward, len(rows) - WARMUP, torch.device("cpu"))
    # 只统计 LR 学到的权重和偏置。保存文件大小还会包括词表与 IDF。
    params = lr.coef_.size + lr.intercept_.size
    return scores, seconds, params


# 功能：按保存的结构和词表还原三种词级模型，并把文章转换为词编号和有效长度。
# 作用：同一套代码覆盖 TextCNN、BiLSTM 和蒸馏学生。学生预测时不读取教师分数。
# 输入：path 是权重文件，key 区分三种词级模型，rows 是 N 篇样本，names 是类名映射，device 是计算设备。
# 输出：返回模型和输入元组 (ids, lengths)。
#       词编号为 (N, 384)，有效长度为 (N,)，无词文章用一个未知词占位。
def load_word_model(path, key, rows, names, device):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["label_names"] != names or saved["max_len"] != text_dataset.MAX_LEN:
        raise ValueError(f"{key} 的类别或长度配置与训练不符。")
    model_class = BiLSTM if key == "bilstm" else TextCNN
    model = model_class(**saved["config"])
    model.load_state_dict(saved["state_dict"])

    # make_dataset 返回的第三项是真实标签。用 _ 忽略它，前向传播只接收前两项。
    ids, lengths, _ = text_dataset.make_dataset(rows, saved["vocab"]).tensors
    # BiLSTM 的打包函数要求有效长度大于 0。统一把无词文章表示成一个 <UNK>。
    empty = lengths == 0
    ids[empty, 0] = text_dataset.UNK_ID
    lengths[empty] = 1
    # BiLSTM 在 CPU 上按长度打包；TextCNN 在 GPU 上按长度构造池化掩码。
    if key != "bilstm":
        lengths = lengths.to(device)
    return model, (ids.to(device), lengths)  # (N, 384), (N,)


# 功能：加载微调后的 BERT 及对应分词器，构建三组形状均为 (N, 256) 的输入。
# 作用：保留微调学到的 20 分类头。空正文仍有 [CLS]、[SEP] 两个有效位置。
# 输入：path 是微调模型目录，rows 是 N 篇样本，names 是类名映射，device 指定输入张量所在设备。
# 输出：返回模型和输入元组 (ids, mask, segments)，分别为词元编号、掩码、句段编号，形状均为 (N, 256)。
def load_bert(path, rows, names, device):
    from transformers import BertForSequenceClassification, BertTokenizerFast

    tokenizer = BertTokenizerFast.from_pretrained(str(path), local_files_only=True)
    model = BertForSequenceClassification.from_pretrained(str(path), local_files_only=True)
    if model.config.id2label != names:
        raise ValueError("BERT 的分类头与数据类别不一致。")
    ids, mask, segments, _ = bert_dataset.make_dataset(rows, tokenizer).tensors
    return model, (ids.to(device), mask.to(device), segments.to(device))


# 功能：关闭 Dropout 和梯度记录，对四个神经网络执行 FP32 前向传播。
# 作用：沿用训练时的输入类型，最后把不同结构都转换为每篇 20 个分数。
# 输入：path 是模型文件或目录，key 是模型标识，rows 是预热和测试样本，
#       names 是类名映射，device 指定运行设备。
# 输出：依次返回测试得分数组 (7532, 20)、前向总秒数和网络参数总数。
@torch.inference_mode()
def predict_neural(path, key, rows, names, device):
    if key == "bert":
        model, inputs = load_bert(path, rows, names, device)
    else:
        model, inputs = load_word_model(path, key, rows, names, device)
    model.to(device).eval()

    # 功能：给模型送入一个批次。作用：只传文本张量，真实标签留到分析阶段评分。
    # 输入：batch 是本批的行切片。按此切片取 BERT 的三个输入张量，或词级模型的词编号和有效长度。
    # 输出：返回本批原始得分张量 (B, 20)。外层 timed_scores 会拼接各批并转换为 NumPy 数组。
    def forward(batch):
        if key == "bert":
            ids, mask, segments = inputs
            output = model(input_ids=ids[batch], attention_mask=mask[batch],
                           token_type_ids=segments[batch])
            return output.logits                # (B, 20)
        ids, lengths = inputs
        return model(ids[batch], lengths[batch])  # (B, 20)

    scores, seconds = timed_scores(forward, len(rows) - WARMUP, device)
    params = sum(p.numel() for p in model.parameters())
    return scores, seconds, params


# 功能：记录实际使用的检查点大小和文件内容摘要。
# 作用：保留本次使用的模型版本，方便发现之后重训造成的文件变化。
# 输入：path 是单个权重文件的路径，或者含有模型和分词器等文件的目录。
# 输出：返回字典，bytes 是文件总字节数，sha256 记录各文件名对应的内容摘要。
def checkpoint_info(path):
    files = sorted(p for p in path.iterdir() if p.is_file()) if path.is_dir() else [path]
    hashes = {}
    for file in files:
        with file.open("rb") as f:
            hashes[file.name] = file_digest(f, "sha256").hexdigest()
    return {"bytes": sum(p.stat().st_size for p in files), "sha256": hashes}


# 功能：把五列预测结果写在同一张表中，另存设备、耗时和检查点信息。
# 作用：后续重画图、复核错例、计算分数都可以读表完成，无需再次跑测试集。
# 输入：test 是测试样本列表，predictions 把模型名映射到预测编号数组 (7532,)，
#       run 记录类别名、设备和耗时等。
# 输出：保存 test_predictions.csv（每行一篇，含五个预测）和 test_run.json（运行信息）。返回 None。
def save_results(test, predictions, run):
    records = []
    for i, row in enumerate(test):
        # 只保存开头少量正文供核对。去掉换行并防止表格软件把开头符号识别为公式。
        preview = row["text"][:180]
        if preview.startswith(("=", "+", "-", "@")):
            preview = "'" + preview
        record = {"source_index": i, "sample_id": row["sample_id"],
                  "真实类别": run["names"][row["label"]]}
        for key, ids in predictions.items():
            record[key] = run["names"][ids[i]]
        record.update({"补充统计": row["flag"], "词数": len(row["tokens"]), "正文开头": preview})
        records.append(record)
    METRICS.mkdir(parents=True, exist_ok=True)
    PREDICTIONS.parent.mkdir(parents=True, exist_ok=True)
    write_table(PREDICTIONS, records)
    (METRICS / "test_run.json").write_text(
        json.dumps(run, indent=2, ensure_ascii=False), encoding="utf-8")


# 功能：使用相同的测试顺序依次评估五份检查点，再调用统计与绘图脚本。
# 作用：所有权重均已由训练、验证阶段确定，这里没有训练、选轮次或调参操作。
# 输入：无需传参。读取固定划分、官方测试数据和 checkpoints 下的五份模型，用前 128 篇验证帖预热。
# 输出：保存逐篇预测及运行信息，再调用 analyze() 生成模型对比表和图。返回 None。
def main():
    train, val = load_splits()
    test, names = load_test(train + val)
    rows = val[:WARMUP] + test  # 前 128 篇只预热，绝不写入测试结果
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else None
    run = dict(names=list(names.values()), count=len(test), batch_size=BATCH, warmup=WARMUP,
               gpu=gpu, torch_version=str(torch.__version__), models={})
    files = {"tfidf_lr": "tfidf_lr.joblib", "textcnn": "textcnn.pt", "bilstm": "bilstm.pt",
             "bert": "bert_best", "textcnn_kd": "textcnn_kd.pt"}
    predictions = {}
    for key, filename in files.items():
        path = CHECKPOINTS / filename
        print(f"开始评估 {key}", flush=True)
        if key == "tfidf_lr":
            scores, seconds, params = predict_lr(path, rows, names)
            hardware = "CPU"
        else:
            scores, seconds, params = predict_neural(path, key, rows, names, device)
            hardware = "GPU" if gpu else "CPU"

        # 每行代表一篇文章，取该行最高分所在的列号。无需先算 softmax。
        predictions[key] = scores.argmax(axis=1)  # (7532, 20) → (7532,)
        run["models"][key] = dict(device=hardware, parameters=params, seconds=seconds,
                                  **checkpoint_info(path))
        print(f"{key} 分数形状 {scores.shape}，前向耗时 {seconds:.3f} 秒", flush=True)
    save_results(test, predictions, run)
    analyze()


if __name__ == "__main__":
    main()
