# 在原 SL-HOI 工作区复核

这里的适配器复用完整研究工作区。独立读出、提取器和训练接口见[主说明](../README.md)。仅安装公开的 SL-HOI 不会生成历史训练折和检测缓存。

## 目录与环境

将本仓库克隆到 SL-HOI 根目录下，与以下目录并列。

```text
SL-HOI/
├── SL-HOI-Qwen-Reader/
├── research/hoi_sets/
├── slhoi_lab/
├── models/
├── datasets/
├── params/
└── pretrained/
```

使用原项目环境。验证版本为 Python 3.10、PyTorch 2.5.1+cu121、torchvision 0.20.1、NumPy 1.26.4、Transformers 5.6.2。图片推理使用 CUDA 和 BF16。配对评估还需 g++ 与 OpenMP。以下命令从 SL-HOI 根目录执行。

```bash
source SL-HOI-Qwen-Reader/workspace/env.sh
W="$READER_ROOT/workspace"
```

默认输出为本仓库内的 `outputs/`，在执行上述命令前可设置 `READER_RUN` 指向独立目录。运行新训练时请另选目录，以免覆盖之前的头和评估记录。默认冻结模型位于 `research/hoi_sets/scratch/qvl2`，可通过 `QWEN_DIR` 指定 Qwen3-VL-2B-Instruct 的本地目录。原实验使用修订版 `89644892e4d85e24eaac8bacfd4f463576704203`。

## 训练和单图预测

HICO 拟合折、调参折与留出折使用原项目 `judgment_data.pull` 的量化特征缓存，默认位于 `/dev/shm/hoi_sets/judgment`。若需重建，先备好原始题单和对应资源，再执行 `python research/hoi_sets/judgment_cache.py fit tune hold`。

```bash
CUDA_VISIBLE_DEVICES=0 python "$W/fit_reader.py"
python "$W/diagnose.py"
```

如果已有读出权重，直接将相应的同名 PT 和 JSON 文件放入 `$READER_RUN`。主方案使用 `both131.pt` 和 `both131.json`。输入任意本地图片，输出路径应是新文件。

```bash
CUDA_VISIBLE_DEVICES=0 python "$W/detect.py" hico photo.jpg "$READER_RUN/hico_demo.json"
CUDA_VISIBLE_DEVICES=1 python "$W/detect.py" swig photo.jpg "$READER_RUN/swig_token.json" --arm token131
```

结果的 `rows` 是更新后的 10 列检测数组，`original_scores` 为输入分数，`questions` 是已选描述和每题 logit。检测器使用原生处理流程。SWiG 单图批量和完整测试批量不同，图像填充可能导致数值变化。

## 固定检测候选的完整评估

需要 `slhoi_lab/runs/rank_inputs/{hico,swig}_release/native/`、对应评测元数据、原标签和 `research/hoi_sets/results/old_runs/` 中的 HICO 原始输出。特征提取仅使用检测结果与图像来选题和计算状态。评估前备齐七组读出权重。

```bash
CUDA_VISIBLE_DEVICES=0 python "$W/read_sl.py" hico
CUDA_VISIBLE_DEVICES=1 python "$W/read_sl.py" swig
python "$W/measure.py" hico
python "$W/measure.py" swig
```

每 240 张图保存一个分片，跳过已完成分片。若已有旧版同格式的原始读出状态，可跳过两条提取命令，在评估前执行 `export READER_STATES="$PWD/research/sl_qwen_reader/states"`。该变量只改变评估时读取的特征目录。换模型或题单时请使用全新的缓存目录。评估要求文件名与题序对齐、发布权重 SHA-256 一致、基线逐类 AP 复现，并在 SWiG 主方案上用 `calc_ap` 交叉验证。

- `hico.json`、`hico_all.json` 和 `swig.json` 保存分组统计。带 all 的 HICO 包含额外的 112 张空图。
- `*_ap.npz` 保存各方法逐类 AP 和分组掩码。SWiG 的数组使用评测词表列号。
- `*_boot.npz` 第 0 行为实测，其余 2,000 行为成对重抽。JSON 的 paired 表示主方案减相应对照的差值及分位区间。

## 事后诊断

```bash
python "$W/exchange.py" hico
python "$W/exchange.py" swig
python "$W/scale_check.py" fit hico swig
```

`exchange.py` 交换两种读出在同一类别内的跨图排序和数值。此诊断需要整批测试分数。`scale_check.py` 在调参图拟合映射后评测两个数据集。单图启用该映射时给 detect.py 传 `--arm scaled`，需要 `quantiles.json` 和主读出头。
