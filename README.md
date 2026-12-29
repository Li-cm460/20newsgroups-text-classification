# 20 Newsgroups 新闻组主题分类与知识蒸馏

本项目根据英文帖子的正文预测所属新闻组，共 20 类。所有模型使用同一份数据划分。训练集有 9,303 篇，验证集有 1,642 篇，官方测试集保留全部 7,532 篇。

## 测试结果

| 模型 | 正确篇数 | Accuracy | Macro-F1 | 模型文件大小（MiB） |
|---|---:|---:|---:|---:|
| BERT | 5,374 | 71.35% | 0.6997 | 418.63 |
| TF-IDF + LR | 5,192 | 68.93% | 0.6753 | 4.07 |
| 蒸馏 TextCNN | 4,923 | 65.36% | 0.6473 | 14.90 |
| TextCNN | 4,785 | 63.53% | 0.6265 | 14.90 |
| BiLSTM | 4,773 | 63.37% | 0.6249 | 15.32 |

![五个模型的测试集 Accuracy 与 Macro-F1，图上两项都按百分制显示](results/figures/test_comparison.png)

与普通 TextCNN 相比，蒸馏学生的结构和参数量相同。它纠正了 573 篇，新增了 435 篇错误，净多答对 138 篇。BERT 的 Accuracy 最高，TF-IDF + LR 的模型文件最小。[完整统计](results/metrics/test_comparison.csv)包含参数量和批量前向耗时，计时不含模型加载、分词或编码。

- [测试集分析](report/官方测试集结果分析.md)讨论了逐类 F1、常见误判、蒸馏前后的变化和推理成本。
- [TextCNN 调参记录](report/TextCNN调参实验.md)比较五组配置，每组按 42、43、44 三个种子重新训练。补充实验只使用训练和验证数据，表中的官方测试成绩仍对应原五份检查点。
- [数据说明](data/下载说明.md)记录数据获取和划分方法。[AI 使用说明](AI_USE.md)列出了辅助完成的工作及核验方式。

## 直接重画结果图

在项目根目录操作。只复现九张测试图和三张调参图时，安装 NumPy、Matplotlib、scikit-learn 及中文字体即可，无需下载数据或模型。绘图会覆盖 `results/figures/` 内的对应 PNG。

```bash
python -m pip install numpy matplotlib scikit-learn
python src/evaluation/plot_test.py
python src/evaluation/plot_tuning.py
```

[绘图设置](src/evaluation/plot_style.py)统一使用 300 dpi，支持微软雅黑、Noto Sans CJK SC 等字体。图中按数据集原名标注类别。混淆矩阵按行归一化，格内数字为篇数，空白为零。调参图的圆点是各次训练的成绩，误差线表示均值上下一个样本标准差。

## 完整复现

原实验使用 Windows、Python 3.12、NVIDIA GeForce RTX 4060 Laptop GPU（8 GB）。建议创建独立环境，安装 [依赖清单](requirements.txt)。PyTorch 按设备单独安装，以下命令对应本次实验的 CUDA 版本。其他平台请参考 [PyTorch 安装说明](https://pytorch.org/get-started/locally/)。

```bash
conda create -n NLP python=3.12 -y
conda activate NLP
python -m pip install -r requirements.txt
python -m pip install torch==2.14.1+cu130 --index-url https://download.pytorch.org/whl/cu130
```

### 1. 下载数据并生成划分

先按[下载说明](data/下载说明.md)在本地生成缓存。下面前两条命令用于探索原始类别分布、文本长度及词频，后两条执行清洗、去重和固定划分。

```bash
python src/data/explore_data.py
python src/data/explore_words.py
python src/data/preprocess.py
python src/data/split_data.py
```

程序过滤邮件头、签名和引用，清洗后保留 10,945 篇官方训练帖。按类别分层，并将具有相同基线词串的帖子整组划分。随机种子为 42。训练部分用于拟合 TF-IDF 和词级词表，验证部分用于选轮次。

### 2. 训练基线、TextCNN 和 BiLSTM

```bash
python src/training/train_tfidf_lr.py
python src/evaluation/evaluate_tfidf_lr.py
python src/training/train_textcnn.py
python src/training/train_bilstm.py
```

基线使用去停用词、提取词干后的词串。TextCNN 和 BiLSTM 使用保留词序的前 384 个词，嵌入维度为 128，每批 64 篇。Adam 初始学习率为 0.002，Dropout 为 0.5，验证 Macro-F1 连续三轮没有刷新最佳值时早停。

### 3. 微调 BERT 并训练蒸馏学生

先将 [bert-base-uncased 指定版本](https://huggingface.co/google-bert/bert-base-uncased/tree/86b5e0934494bd15c9632b12f734a8a67f723594) 的配置、分词器和权重下载到本地。以下命令需要联网，后续训练脚本从本地加载。

```bash
hf download google-bert/bert-base-uncased config.json tokenizer.json tokenizer_config.json vocab.txt model.safetensors --revision 86b5e0934494bd15c9632b12f734a8a67f723594 --local-dir pretrained_models/bert-base-uncased
python src/training/train_bert.py
python src/distillation/generate_teacher_logits.py
python src/distillation/train_distillation.py
```

BERT 每篇保留 256 个词元位置，每批 8 篇，使用 AdamW 微调 3 轮，峰值学习率为 0.00002。教师仅对训练集生成原始得分，学生按样本编号对齐得分和标签。温度为 4，软标签损失权重为 0.5。预测时学生独立运行。

### 4. 测试与补充实验

```bash
python src/evaluation/evaluate_test.py
python src/training/tune_textcnn.py
python src/evaluation/plot_tuning.py
```

第一条命令在五份权重确定后运行一次。若本地已有逐篇预测，可运行 `python src/evaluation/analyze_test.py` 重新计算得分。后两条命令复现独立的[调参计划](configs/textcnn_tuning.json)，不接触官方测试集。只想重画图时请使用上面的绘图命令。

## 文件位置

| 目录 | 内容 |
|---|---|
| [src](src) | 数据处理、模型结构、训练、蒸馏和评估代码 |
| [results/metrics](results/metrics) | 逐轮指标、逐类成绩、混淆矩阵计数和运行信息 |
| [results/logs/textcnn_tuning](results/logs/textcnn_tuning) | 15 次训练日志和实际使用的配置 |
| [results/figures](results/figures) | 探索、基线验证、官方测试和调参图片 |
| [report](report) | 两份中文实验分析 |

原始邮件、清洗数据、样本划分清单、逐篇预测、预训练模型和检查点只在本地保存。重新训练会覆盖对应结果，请在需要保留旧结果时另存副本。设备、依赖版本和随机性可能影响重训成绩。
