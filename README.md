# SL-HOI Qwen Reader

用一个 **262,337 参数**的读出头，将冻结的 Qwen3-VL-2B-Instruct 接到 [SL-HOI](https://github.com/MPI-Lab/SL-HOI) 的检测结果上。SL-HOI 给出人框、物框和交互类别，读出头判断整张图是否支持这项交互。训练只更新读出头。

![从 SL-HOI 的检测结果选题，用 Qwen 的回答前状态修正排序分数](docs/architecture.png)

## 实验结论

在同一批发布权重的检测结果上重放。表中为检测 Full mAP，括号内是相对本地基线的百分点变化。增益按未舍入数值计算。

| 输入和训练方式 | HICO-DET Default | SWiG-HOI |
| --- | ---: | ---: |
| SL-HOI 原始输出 | 44.73 | 24.73 |
| 只用 Yes/No 首词分差训练校准头 | 46.76 (+2.02) | 26.98 (+2.25) |
| 只读第 20、28 层状态 | 46.23 (+1.50) | 26.91 (+2.18) |
| **双层状态和首词分差，加跨图排序损失** | **46.20 (+1.46)** | **26.90 (+2.17)** |

图像级核验提高了两个数据集的分数。相较只用首词分差的校准头，主方案在 HICO 低 0.56 点，在 SWiG 低 0.09 点。当前检测实验未验证额外中间层的独立收益。详见[实验说明](docs/experiments.md)和[逐组指标](docs/summary.csv)。

## 在 CPU 上运行

Python 3.10 及以上。以下命令使用合成数据，包含读出头训练、选题和重排。无需下载图片或模型权重。

```bash
git clone https://github.com/YanboHUANG1529/SL-HOI-Qwen-Reader.git
cd SL-HOI-Qwen-Reader
python -m pip install -e .
python -m unittest discover -s tests -v
python -m examples.demo
```

## 核心代码

| 文件 | 功能 |
| --- | --- |
| [model.py](slhoi_reader/model.py) | 读出头、消融模式和每 64 通道一组的 int8 量化 |
| [qwen.py](slhoi_reader/qwen.py) | 共享图像前缀，各题独立计算，捕获第 20、28 层隐藏状态 |
| [ranking.py](slhoi_reader/ranking.py) | 按类别选题，给同图同类别的检测乘相同系数 |
| [training.py](slhoi_reader/training.py) | 拟合折标准化、同类别跨图采样、二元交叉熵和排序损失 |
| [inference.py](slhoi_reader/inference.py) | 直接接收原始检测器的输出，保持行序和框坐标 |

### 训练自己的读出头

每张图准备 K 个不同的交互问题。每个问题的标签为这张图是否标注了该交互。用图像划分拟合和调参数据。图片中未提问的类别不参与损失。

```python
import torch
from slhoi_reader.training import Questions, fit

# columns、gap、labels 形状均为 [B,K]。hidden 为 [B,K,2,2048]。
# columns 用词表列号，填充位置为 -1。gap 为 Yes 和 No 的 logit 差。
train = Questions.from_hidden(columns, hidden, gap, labels, device="cuda")
tune = Questions.from_hidden(val_columns, val_hidden, val_gap, val_labels, device="cuda")
reader, record = fit(train, tune, mode="both", seed=131, weight=0.15)
torch.save(reader.cpu().state_dict(), "reader.pt")
```

若输入来自 `Snapshot.get(images, columns.clip(min=0))`，可直接调用 `Questions.from_cache(columns, x["values"], x["scale"], x["score"][..., 0], labels)`。这里 x 是该次调用返回的字典。每个训练样本的图像只出现一行。读出模式见[实验说明](docs/experiments.md)。

### 对真实检测结果重排

安装可选依赖 `python -m pip install -e '.[qwen]'`。使用本地 [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) 权重及支持 BF16 的 GPU。先训练或加载对应的读出权重。

```python
from slhoi_reader import Reader
from slhoi_reader.inference import Presence
from slhoi_reader.qwen import Snapshot

# vocab 是有序的全局交互 ID 列表，texts 是相同顺序的完整描述列表。
# 例如 "A person riding a bicycle."。SWiG 的全局 ID 与评测列号需要映射。
qwen = Snapshot("/path/to/Qwen3-VL-2B-Instruct", texts)
model = Reader.load("reader.pt", mode="both")
post = Presence("hico", vocab, texts, qwen, model)
adjusted, evidence = post.adjust(image, rows)
```

`image` 是 PIL 图片，`rows` 是 NMS 后的 [N,10] 数组，每行依次为全局交互 ID、原分、人框 xyxy 和物框 xyxy。返回的排序分数允许超过 1。同图同类的两对框会乘相同系数，因此无法纠正动作分错人或漏框。

## 完整工作区复核

[工作区适配器](workspace/README.md)提供单图检测、七组训练、特征提取、两套检测评估和配对重抽。需要另备原研究工作区中的 `slhoi_lab`、`research/hoi_sets`、相关模型和数据。独立的 `slhoi_reader` 包不依赖这些目录。仓库只收录代码、说明、结构图及汇总指标。原始图片、标注、缓存和模型权重均留在本地。

本项目沿用 SL-HOI 的 [MIT 许可](LICENSE)。外部模型和数据集各自遵循其原许可。
