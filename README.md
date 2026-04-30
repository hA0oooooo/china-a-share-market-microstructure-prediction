# China A-Share Market Microstructure Prediction

Participants are tasked with building predictive models using high-fidelity, aggregated Level 2 market data.

项目的整体框架目标，是一次面向低信噪比金融市场的建模尝试：希望结合深度学习模型的表达能力与 vibe coding 的实验方式，在复杂、嘈杂、充满不确定性的微观结构数据中，捕捉可泛化的市场信号。项目关心的是建立一套能持续试错、快速迭代、并且便于解释实验方向的研究流程。项目代码框架也保持了工程性的简洁：数据预处理、模型训练、树模型补充、预测导出与最终融合之间职责清晰、接口直接，便于后续探索新的策略。正式提交的 submission ID 分别是 `52184784` 和 `52184600`，Public Score 为 0.2490。


### 0. 提交版本

**版本依赖**

建议使用 Python `3.11`，依赖直接安装：

```bash
pip install -r requirements.txt
```

如果要复现深度学习训练，请确认安装的是和本机 CUDA 对应的 GPU 版 `torch`。

**数据预处理**

原始数据存放在根目录 `data/raw/` 下。先运行预处理脚本，把 parquet 转成 `cache/panel_cache`，同时生成后续训练所需的 transform cache，支持根据机器性能调整预处理参数：

```bash
python prepare_data.py
python prepare_data.py --threads 32 --memory-limit 128GB
```

**深度学习模型训练**

基础深度模型模型权重存放在 `cache/experiments/csrt_multisnap_context/full_train/last.pt`，对应训练命令如下：

```bash
OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 train_full.py --experiment-name csrt_multisnap_context --seed 42
```

我们实际使用的是 `4` 卡 DDP，也就是 `cuda:0,1,2,3`，`per_device_train_batch_size=10`，日志里单卡峰值显存约 `44.3 GB`。如果单卡显存更小，优先下调 `src/config.py` 中的 `full_train.per_device_train_batch_size`。

该深度学习模型预测后的计算来的残差继续交给树模型拟合，由此得到第一个预测文件，更换种子再次进行训练深度模型，并用树模型拟合残差，得到第二个预测文件。最终预测文件是两个预测文件的按比例混合。

以下命令可以更换种子重新进行训练

```bash
OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 train_full.py --experiment-name csrt_multisnap_context_seed43 --seed 43
```

**树模型训练**

`lgb_residual_context` 是基于 `--seed 42` 深度学习模型预测的残差拟合的树模型，`--seed 43` 同理可以训练

```bash
python train_tree.py --experiment-name lgb_residual_context_seed --mode residual --seed 42 --deep-checkpoint cache/experiments/csrt_multisnap_context_seed/full_train/last.pt
```

**预测导出**

深度学习模型与残差树模型组合导出的预测文件命令如下：

```bash
python predict.py --model tree --checkpoint cache/experiments/lgb_residual_context/full_train/model.txt --output cache/experiments/lgb_residual_context/full_train/submission_tree.csv
```

residual tree 在预测时会自动读取同目录 `config.json` 中记录的 `deep_checkpoint`

更换不同种子的预测文件输出：

```bash
python predict.py --model tree --checkpoint cache/experiments/lgb_residual_context_seed43/full_train/model.txt --output cache/experiments/lgb_residual_context_seed43/full_train/submission_tree.csv
```

**预测文件融合**

```bash
python blend.py --submission new=cache/experiments/lgb_residual_context_seed43/full_train/submission_tree.csv --submission old=cache/experiments/lgb_residual_context/full_train/submission_tree.csv --blend 0.55-0.45=new:0.55,old:0.45 --blend 0.6-0.4=new:0.6,old:0.4 --output-dir cache/experiments/blends/final
```

最终生成的文件是 `cache/experiments/blends/final/0.55-0.45.csv` 和 `cache/experiments/blends/final/0.6-0.4.csv`。


### 1. 环境准备

本项目建议使用 Python 3.11，根目录的 `requirements.txt` 已包含运行所需的最小依赖集合。核心依赖包括：

- `torch`：深度学习训练与推理
- `numpy`：数组与内存映射处理
- `duckdb`：原始 parquet 数据流式读取与排序
- `pyarrow`：parquet 读写
- `lightgbm`：树模型与残差拟合

原始数据默认放在 `data/raw/` 下，关键路径由 `src/config.py` 统一管理，例如：

- `data/raw/train.parquet`
- `data/raw/test.parquet`
- `data/raw/sample_data.csv`

仓库中的 `cache/**`、`logs/**`、`data/raw/**` 已被 `.gitignore` 忽略，因此代码托管平台不会包含训练产物和原始数据。


### 2. 数据预处理

比赛数据来自真实的高频市场微观结构数据，原始数据主要分为两部分：

- `data/raw/train.parquet`：历史训练数据，用于模型训练与验证。
- `data/raw/test.parquet`：测试数据，用于生成最终提交结果。

这两份 parquet 文件都以 `stockid` 分区组织，便于按股票读取和处理，另外还提供了一个 `data/raw/sample_data.csv`，它不是完整训练集，而是一个小样例，主要用于帮助理解字段含义和数据 schema。

从字段上看，原始数据大致包含以下几类信息：

- `stockid`：股票编号，范围是 `0` 到 `499`。同一个 `stockid` 在训练集和测试集中含义一致，因此模型可以学习股票层面的稳定特征。
- `dateid`：交易日编号，从 `0` 开始递增。一般可以把它理解为交易日时间轴上的离散索引。
- `timeid`：日内时间编号，范围大致是 `0` 到 `238`，表示当天的离散时点。
- `exchangeid`：股票所属交易所的类别特征。
- `f0` 到 `f383`：匿名化后的微观结构特征，也是主要的模型输入。
- `LabelA`：主评分标签，是比赛最终关注的预测目标。
- `LabelB`、`LabelC`：辅助标签，可用于多任务学习或辅助建模。

从样本顺序看，训练数据在 parquet 中按 `stockid`、`dateid`、`timeid` 排序保存；而在项目内部，为了后续窗口切片和时序建模，预处理阶段会进一步把数据重排成以 `dateid -> timeid -> stockid` 为主轴的 panel 结构。

数据预处理入口是 `prepare_data.py`。它负责把原始 parquet 整理成后续训练直接可用的缓存格式，并为 cross validation 预先生成各折的变换结果。

`prepare_data.py` 的主要流程如下：

- 读取配置并解析命令行参数 `--threads`、`--memory-limit`
- 建立日志文件并打印当前预处理配置
- 通过 `prepare_data.lock` 文件锁避免重复启动
- 调用 `datasets.cache_builder.prepare_cache(...)` 构建 panel cache
- 调用 `training.builders.prepare_all_fold_transforms(...)` 为每个 fold 生成变换缓存和 manifest

`prepare_cache(...)` 位于 `src/datasets/cache_builder.py`，是整个预处理的核心。它主要做了几件事：

- 从 `train.parquet` 和 `test.parquet` 中抽取全局轴：
  - `stock_ids.npy`
  - `time_ids.npy`
  - `exchange_by_stock.npy`
- 为 `train` 和 `test` 分别构建四维 panel 缓存，逻辑顺序统一为 `dateid -> timeid -> stockid`
- 将特征写入 `raw.f32.mmap`
- 将缺失标记写入 `mask.u8.mmap`
- 将训练标签 `LabelA/LabelB/LabelC` 写入 `labels.f32.mmap`
- 将原始行顺序写入 `row_index.i64.mmap`
- 保存每个 split 的 `date_ids.npy` 与 `meta.json`

这些缓存文件的意义是：

- `raw.f32.mmap`：将原始表格重排后的特征主张量，后续训练时直接按窗口读取
- `mask.u8.mmap`：对应特征位置是否缺失，训练和特征变换时都要使用
- `labels.f32.mmap`：训练集标签，测试集该文件仍保留相同形状但不含有效监督
- `row_index.i64.mmap`：记录样本回到原始顺序时的索引，预测导出时要靠它恢复排序
- `meta.json`：记录行数、日期数、时间数、股票数、特征数与缺失率

在实现上，`prepare_cache(...)` 采用 DuckDB 流式读取 parquet，并对原始数据做排序：

- 查询语句由 `_build_stream_query(...)` 生成
- 读取时按 `ORDER BY dateid, timeid, stockid`
- 每批大小由 `config.data.prepare_batch_rows` 控制
- DuckDB 线程数和内存上限可由命令行覆盖

除了 panel cache，预处理的第二个关键部分是 `src/training/builders.py` 中的 `prepare_all_fold_transforms(...)`。这一阶段会为每个验证折生成：

- `quantile_table.npz`：近似 RankGauss / 分位数变换表
- `gauss_train.f16.mmap`：训练集变换后的特征
- `gauss_test.f16.mmap`：测试集变换后的特征
- `train_manifest.npy`
- `val_manifest.npy`
- `wf_manifest.npy`
- `test_manifest.npy`
- `transform_meta.json`

这里的 manifest 可以理解为“窗口级样本索引表”，后续 `PanelWindowDataset` 会按 manifest 把四维 panel 切成固定长度的时间窗口。这样做的好处是：

- 原始数据预处理一次后可重复使用
- CV 各折共享相同的底层 panel cache
- 训练时不需要反复扫描 parquet

如果只看使用方式，预处理通常只需要执行一次：

```bash
cd /mnt/data/haoyang/workspace/kaggle
python prepare_data.py
```

如果机器资源和默认配置不匹配，可以调整 DuckDB 线程和内存上限：

```bash
python prepare_data.py --threads 32 --memory-limit 128GB
```

### 3. 项目结构

项目主要分为以下几部分：

- `src/datasets`：数据缓存构建、窗口切片、RankGauss 变换、full-train 数据集定义
- `src/models`：深度学习模型结构，包括早期 panel transformer 和后期 CSRT 系列
- `src/training`：训练循环、优化器与调度器、实验汇总、数据加载构建器
- `src/utils`：日志、IO、锁、随机种子、分布式初始化等通用工具
- `cache`：本地产生的缓存、实验产物、submission、blend 结果
- `logs`：预处理、训练、树模型训练等日志
- 根目录脚本：提供不同阶段的训练、推理和融合入口

重要的目录和文件如下：

- `src/config.py`：项目总配置入口。包含数据维度、模型超参、训练超参、目录路径等默认值。
- `src/datasets/cache_builder.py`：把 parquet 转成 panel cache 的核心代码。
- `src/datasets/dataset.py`：`PanelCache` 与 `PanelWindowDataset` 的定义，主要服务于 cross validation。
- `src/datasets/full_dataset.py`：full-train 与 full-test 的数据集定义，主要服务于 `train_full.py` 和 `train_tree.py`。
- `src/datasets/rankgauss.py`：近似 RankGauss 变换实现，负责把原始特征映射到更平滑的分布。
- `src/training/builders.py`：构建各 fold 的 loader、transform cache、manifest，是 `prepare_data.py` 和 `train.py` 的桥梁。
- `src/training/engine.py`：CV 主训练循环，负责反向传播、评估、EMA、checkpoint、预测收集等。
- `src/training/experiment.py`：fold 级预测合并、OOF 汇总、submission 导出。
- `src/models/panel_transformer.py`：较早的 panel transformer 主体，对应 `train.py` 这条 cross validation 训练链。
- `src/models/csrt_transformer.py`：后期的 `CrossSectionalResidualTemporalTransformer`，也是 `train_full.py` 主线使用的深度模型。
- `src/tree_features.py`：树模型特征工程入口，包含原始统计特征、市场残差、交易所残差，以及可选 deep prediction 特征。
- `train.py`：cross validation 主入口。
- `train_full.py`：full-data 深度学习训练入口。
- `train_tree.py`：树模型训练入口，支持 standalone 和 residual 两种模式。
- `predict.py`：统一的预测导出入口，支持 panel、CSRT、tree 三类模型。
- `blend.py`：对多个 submission CSV 做逐行加权融合。
- `prepare_data.py`：预处理入口。

从职责上看，可以把项目理解成两条主线：

- `train.py` + `src/training/*`：负责 cross validation 验证、看 OOF 和实验对比
- `train_full.py` / `train_tree.py` / `predict.py` / `blend.py`：负责 full-data 复训、出最终提交文件

如果只看本文最主要的两个 full-train 例子，可以直接关注：

- `cache/experiments/csrt_multisnap_context/full_train/`：单深度学习模型
- `cache/experiments/lgb_residual_context/full_train/`：树模型残差加深度学习模型


### 4. 训练和测试脚本

`prepare_data.py`：预处理原始 parquet，构建 panel cache，并为 CV 准备所有折的特征变换缓存。

常用命令：

```bash
python prepare_data.py
python prepare_data.py --threads 32 --memory-limit 128GB
```


`train.py`：进行 cross validation 训练与验证，输出 OOF、fold 级预测和 CV submission。

当前参数较简单：

```bash
python train.py
python train.py --fold-index 0
```

运行后通常会在 `cache/experiments/<experiment>/<validation_mode>/fold_xx/` 下生成：

- `best.pt`
- `config.json`
- `summary.json`
- `val_pred.parquet`
- `test_pred.parquet`

并在实验目录生成：

- `oof.parquet`
- `oof_summary.json`
- `date_metrics.parquet`
- `stock_metrics.parquet`
- `submission.csv`


`train_full.py`：在全量训练集上训练深度学习模型。正式说明里主要以 `cache/experiments/csrt_multisnap_context/full_train/` 作为单深度学习模型示例；该目录当前可见 `config.json` 与 `submission_last.csv`，如果需要重新训练，可使用下面的命令。  

关键参数：

- `--experiment-name`：实验目录名
- `--seed`：训练随机种子
- `--init-checkpoint`：可选，加载部分权重初始化
- `--resume-checkpoint`：可选，从已有 checkpoint 续训

示例：

```bash
OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 train_full.py \
  --experiment-name csrt_multisnap_context \
  --seed 42
```

输出目录通常是：

- `cache/experiments/<experiment-name>/full_train/`

核心文件包括：

- `last.pt`
- `epoch_*.pt`
- `config.json`

`train_tree.py`：训练树模型。支持两种模式，分别是 `standalone` 树模型直接拟合目标以及 `residual` 树模型拟合残差 `target - deep_pred`，其中 residual 模式是提交文件的用法。它会先加载一个 deep checkpoint，再在树特征中加入 deep prediction 相关信息，并学习 residual。正式说明里主要以 `cache/experiments/lgb_residual_context/full_train/` 作为残差树模型示例；该目录当前可见 `model.txt`、`metrics.json`、`config.json` 与 `submission_tree.csv`。

关键参数：

- `--experiment-name`
- `--seed`
- `--mode residual|standalone`
- `--deep-checkpoint`

示例：

```bash
python train_tree.py \
  --experiment-name lgb_residual_context \
  --seed 42 \
  --deep-checkpoint cache/experiments/csrt_multisnap_context/full_train/last.pt
```

输出目录通常是：

- `cache/experiments/<experiment-name>/full_train/`

核心文件包括：

- `model.txt`
- `metrics.json`
- `config.json`


`predict.py`：统一导出预测文件，它支持三类模型：

- `--model panel`：用于 `train.py` 对应的 CV 路线
- `--model csrt`：用于 `train_full.py` 训练出的 deep 模型
- `--model tree`：用于 `train_tree.py` 训练出的树模型

常用命令：

```bash
python predict.py --model csrt \
  --checkpoint cache/experiments/csrt_multisnap_context/full_train/last.pt \
  --output cache/experiments/csrt_multisnap_context/full_train/submission_last.csv
```

```bash
python predict.py --model tree \
  --checkpoint cache/experiments/lgb_residual_context/full_train/model.txt \
  --output cache/experiments/lgb_residual_context/full_train/submission_tree.csv
```

需要注意的是，residual tree 在预测时会再次加载其 `config.json` 中记录的 `deep_checkpoint`。


`blend.py`：对多个 submission 文件做逐行加权平均。

示例：

```bash
python blend.py \
  --submission deep=cache/experiments/csrt_multisnap_context/full_train/submission_last.csv \
  --submission residual=cache/experiments/lgb_residual_context/full_train/submission_tree.csv \
  --blend deep_residual=deep:0.9,residual:0.1 \
  --output-dir cache/experiments/blends/current
```

输出目录通常会生成融合后的若干 `*.csv` 以及 `blend_manifest.json`


### 5. 模型版本说明

早期与基线阶段

- `panel_transformer`：是较早的 cross validation 路线，对应 `train.py` 和 `src/models/panel_transformer.py`，它提供了完整的 CV、OOF 和 fold ensemble 流程，是很多后续实验的工程基础。

- `csrt_full`：核心思想是使用更明确的 cross-sectional residual temporal 结构，只做 `LabelA` 主任务建模。

- `csrt_lr`：在 `csrt_full` 基础上调整学习率和训练策略的版本，主要目的是验证“继续精修优化器超参”是否能稳定抠分。

CSRT 架构探索阶段

- `csrt_gatex`：引入轻量 context gate，希望增强横截面上下文建模。

- `csrt_timepool`：重点尝试不同的时间维摘要方式。

- `csrt_dualpath`：把时序路径和截面路径拆开处理，试图更清楚地分离两类信息。

- `csrt_crosswrite`：强化截面信息回写，希望提升 stock token 与全局 token 之间的信息交换。

多快照主线

- `csrt_multisnap`：核心思路是保留 CSRT 的截面-时序建模框架，同时让模型关注最后多个 snapshot，并通过 attention pooling 聚合。

- `csrt_multisnap_tune`：对 `csrt_multisnap` 做低学习率续训或微调的版本，验证继续训练的边际效益。

- `csrt_multisnap_context`：在 `csrt_multisnap` 基础上，额外引入 engineered context，`CSRTConfig.use_engineered_context` 就是为这类实验准备的；在本文里，它也是最主要的单深度学习模型示例。

树模型阶段

- `lgb_snapshot`：早期树模型尝试，验证树模型是否能从快照级统计中学到额外信息。

- `lgb_baseline`：整理后的树模型基础版，更像一条树侧基准线。

- `lgb_context`：standalone 树模型的重要版本，通常不依赖 deep checkpoint，而是直接用工程化统计特征做预测，在最终融合阶段，这条线更多扮演“补充视角”的角色。

- `lgb_residual_context`：不直接预测目标，而是站在 deep 模型之后学习 residual，训练时先用 deep 模型产生 `deep_pred`，然后让树学习：`residual = target - deep_pred`，推理时再把树预测到的 residual 加回去，得到最终预测；在本文里，它是最主要的“树模型残差加深度学习模型”示例。

融合阶段

- `blend.py`：可以直接对 `cache/experiments/csrt_multisnap_context/full_train/submission_last.csv` 和 `cache/experiments/lgb_residual_context/full_train/submission_tree.csv` 做加权融合，用来展示单深度学习模型与残差树模型的组合方式。


### 6. 输出

`cache/panel_cache`

由 `prepare_data.py` 生成，是整个项目的数据底座。

- `stock_ids.npy`
- `time_ids.npy`
- `exchange_by_stock.npy`
- `cache_summary.json`
- `train/`
- `test/`

其中 `train/` 和 `test/` 内通常包含：

- `raw.f32.mmap`
- `mask.u8.mmap`
- `labels.f32.mmap`
- `row_index.i64.mmap`
- `date_ids.npy`
- `meta.json`


`cache/transforms`

由 `prepare_all_fold_transforms(...)` 生成。  
目录结构一般类似：

- `cache/transforms/<experiment>/<validation_mode>/fold_00/`
- `cache/transforms/<experiment>/<validation_mode>/fold_01/`

典型文件包括：

- `quantile_table.npz`
- `transform_meta.json`
- `gauss_train.f16.mmap`
- `gauss_test.f16.mmap`
- `train_manifest.npy`
- `val_manifest.npy`
- `wf_manifest.npy`
- `test_manifest.npy`


`cache/experiments`

这是最重要的实验输出目录。

对 `train.py` 的 CV 路线来说，目录通常是：

- `cache/experiments/<experiment>/<validation_mode>/fold_xx/`

常见文件：

- `best.pt`
- `config.json`
- `summary.json`
- `val_pred.parquet`
- `test_pred.parquet`
- `metrics.jsonl`

实验根目录还会有：

- `oof.parquet`
- `oof_summary.json`
- `date_metrics.parquet`
- `stock_metrics.parquet`
- `submission.csv`

对 `train_full.py` / `train_tree.py` 的 full-train 路线来说，目录通常是：

- `cache/experiments/<experiment>/full_train/`

深度学习实验常见文件：

- `last.pt`
- `epoch_*.pt`
- `config.json`
- `submission_last.csv`

树模型实验常见文件：

- `model.txt`
- `metrics.json`
- `config.json`
- `submission_tree.csv`


`cache/experiments/blends`

用于保存融合结果。

常见文件：

- `*.csv`
- `blend_manifest.json`

`blend_manifest.json` 会记录：

- 每个输入 submission 的路径
- 每个融合文件的名字
- 使用的权重
- 总行数


`logs`

日志目录按阶段分开保存，常见结构包括：

- `logs/prepare_data/`
- `logs/train/`
- `logs/train_full/`
- `logs/train_tree/`

作用分别是：

- `prepare_data`：原始数据缓存构建和 fold transform 预处理日志
- `train`：cross validation 训练日志
- `train_full`：full-data 深度学习训练日志
- `train_tree`：树模型训练日志
