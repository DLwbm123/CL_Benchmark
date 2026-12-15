# 六域 ResUNet 与 SAM 的配对对照

[训练前协议](协议.md) · [实验报告](结果.md) · [汇总数据](totals.json)

问题是固定数据、更新轮数、选模型规则和指标后，两种六域分割流程各自从回放中得到多少收益。R0 和 R1 是本轮训练的 ResUNet32 顺序微调与经验回放。D3 和 D4 是之前的 SAM ViT-B 共享 LoRA 与共享 LoRA + ER。四组均无需域 ID 或手工框。按两套训练流程报告，不把跨流程差距当作预训练本身的效应。

## 从汇总复算

用 Python 3.11 或更高版本在本目录执行以下命令。无需 GPU、影像或权重。

```sh
python3 -B - < rebuild.py
```

[复算脚本](rebuild.py)根据四组逐种子、逐阶段和逐域均值核对最终分数及转移量。区间在受控环境内从病例分数计算，公开汇总只保留其端点。每组 5 个种子，未舍去低分种子。

| 输出 | 说明 |
|---|---|
| [指标汇总](tables/summary.csv) | 每项指标的有效种子数、均值、样本标准差，最终前景 A-Dice 另有重采样区间 |
| [逐种子](tables/seeds.csv) | 每组各 5 行，旧域指标取前五域 |
| [阶段矩阵](tables/matrix.csv) | 第 0 行是刚初始化的读出，第 1–6 行是各阶段的选中权重 |
| [逐域统计](tables/domains.csv) | 初学和最终前景 Dice 及变化 |
| [配对差](tables/contrasts.csv) | 每个差值方向的 5 个逐种子差、均值、SD 和正差次数 |
| [训练记录](tables/training.csv) | 首域 S 在 R0 和 R1 间共享，验证分数采用 0–1 范围，时间包含同卡并发等待 |
| [回放核查](tables/replay.csv) | 需要回放的 25 个阶段，按历史域和当前域拆分抽样量，按来源域列出累计去重的旧切片数量 |

## 受控复现

1. 准备有权访问的原六域数据、基准代码和 SAM 汇总所需的原始病例分数。使用 Python 3.12、PyTorch 2.7.1+cu128、cuDNN 9.7.1、NumPy 1.26.4、h5py 3.16.0。设置 `ROOT_PATH` 为已有基准目录，内含 `data/Domain_Prostate`、`experiments/20261026/code` 及 `experiments/20261212_four/src`，后两处包含 [ResUNet](../../backbone/ResUnet.py) 和已有的[数据加载](../benchmark_checks_20261212/src/common.py)与[训练步](../benchmark_checks_20261212/src/engine.py)。`SEQUENCE_PATH` 指向[原 SAM 实验](../foundation_models_20261201)受控工作目录，D3、D4 的第 1–3 个种子来自 `main`，第 4、5 个来自 `added`，保留原阶段记录和测试统计。
2. 在数据盘创建空目录，使用权限掩码 077。放入本目录的 `src`，建立 `state`、`weights`、`private`、`summary`、`logs`、`cache` 和 `tmp`。首次准备即将 Unix 起点写入 `state/start`。临时文件、CUDA 与 Python 缓存放在新目录下。设 `PYTHONDONTWRITEBYTECODE=1`、`CUBLAS_WORKSPACE_CONFIG=:4096:8`、`CUDA_DEVICE_ORDER=PCI_BUS_ID`，OMP 和 MKL 各 2 线程，OpenBLAS 1 线程。将新目录的 src 及原 Python 依赖目录加入 PYTHONPATH。
3. 用[单卡控制器](../class_test_20261213/src/guard.py)经标准输入启动[调度脚本](src/runner.py)，全程仅暴露 GPU 0，`DEVICE_INDEX=0`，`DEVICE_UUID` 与 `CUDA_VISIBLE_DEVICES` 为相同物理 UUID，`ENTRY=runner`、`BLOCK=01`、`REQUIRE_MB=15500`。程序使用 `python -B -u -` 从标准输入运行。五个种子在同一张卡上并发，每个种子完成首域后依次训练两条分支。控制器对整个进程组使用统一的 22 小时硬时限和 8 GB 目录停止线。恢复时保留起点和日志，使用新的两位控制编号。
4. [训练与读出](src/fit.py)复用既有的 BF16 前向、FP32 交叉熵与无动量 SGD 训练步。只在完整批次使用 CUDA 图，尾批保留。利用 BatchNorm 计数器核对实际步数，保存相应运行统计，重载后核对选中轮次的验证分数。首域保留 50 轮后的完整蓄水池供 R1 续用。[抽样模块](src/bank.py)按[原回放算法](../foundation_models_20261201/run.py)保留抽样流和最多 32 个跨域样本，记录总抽样和来源域。模型更新时历史和当前样本合并计算平均损失。每个种子两组全部选完权重后执行测试。[状态定义](src/record.py)包含固定形状、步数和验证规则。
5. 所有种子退出成功后，在受控工作目录通过标准输入运行 [aggregate.py](src/aggregate.py)，仅需 CPU。检查 31 个病例的标签和体积计数在全部新增测试间对应，验证每组的阶段矩阵。将 `summary/totals.json` 作为唯一公开统计输入，按上文复算。原始影像、回放样本、权重、病例级统计和私有日志均不随本目录发布。
