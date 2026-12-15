# 已知域编号下的 SAM 参数隔离

[预先固定的协议](协议.md) · [结果报告](结果.md) · [统计输入](totals.json)

每个种子独立训练六套 Q/V LoRA 和 mask decoder 可训练参数。每个域从同一预训练 SAM ViT-B 初始化，域之间不传递训练权重。训练和评测都使用已有的 Domain-CL 数据顺序与 256 × 256 无框配置。测试时明确给定真实域编号。这相当于使用已知域编号的六个单域模型，共享完全冻结的部分。

## 在本地复算报告

在本目录使用 Python 3.11 或更高版本。无需 GPU、深度学习框架或患者数据。

```sh
python3 -B - < rebuild.py
```

[复算脚本](rebuild.py)使用两类统计。每个种子和已见域的分数可直接复算全部均值、标准差、BWT 和 BWTR。逐病例重采样的区间以及逐像素核对使用受控环境汇总的数值，这两项原始计算需要相应的数据访问权限。

| 文件 | 内容 |
|---|---|
| [汇总](tables/summary.csv) | 指标、有效种子数、均值和样本标准差，known_domain 代表是否提供真实域编号 |
| [逐个种子](tables/seeds.csv) | 五组的最终分数、初学分数、前五域均值与遗忘量 |
| [阶段测试](tables/seen.csv) | 各组五个种子的已见域测试分数，阶段和域从 1 编号 |
| [训练审计](tables/training.csv) | 方案 B 的 30 个分支，验证集选中轮次、复核分数（0–1）、更新数、参数量与运行时记录 |
| [旧域核对](tables/invariance.csv) | 每次旧域复测的比较像素数、变化像素数、病例数、最大 Dice 差 |
| [描述性对照](tables/contrasts.csv) | 方案 B 减历史组的逐种子 A-Dice 差及种子与病例交叉重采样区间 |
| [首域核对](tables/first_domain.csv) | 对照 D3 的首批损失绝对差、首轮累计损失绝对差及首域初学 Dice 有符号差 |

## 受控环境中的训练与测试

1. 使用有权访问的同版本数据、SAM ViT-B 权重和基准代码。软件环境为 Python 3.12、PyTorch 2.7.1+cu128、cuDNN 9.7.1、NumPy 1.26.4 和 h5py 3.16.0。原六域工作目录由 `SEQUENCE_PATH` 指定，内含[基准入口](../foundation_models_20261201/run.py)、授权的 SAM 代码和 `weights/a.pth`。令 `BUNDLE_DATA` 指向包含 `Domain_Prostate` 的数据目录，`REFERENCE_CODE` 指向对应的基准代码快照。
2. 在数据盘建立全新受控目录，权限掩码为 077。复制 `src`，创建 `state`、`weights`、`logs`、`summary`、`tmp`、`cache` 和 `private`。在 `state/start` 写入首次准备时的 Unix 秒数。将工作目录的 `src` 和受控环境的依赖目录加入 `PYTHONPATH`，全部缓存和临时文件指向该工作目录。设置 `PYTHONDONTWRITEBYTECODE=1`、`CUBLAS_WORKSPACE_CONFIG=:4096:8`、`CUDA_DEVICE_ORDER=PCI_BUS_ID`，OMP 与 MKL 各 2 线程，OpenBLAS 1 线程。
3. 用[既有单卡控制器](../class_test_20261213/src/guard.py)经标准输入启动 [runner](src/runner.py)。令 `ENTRY=runner`、`BLOCK=01`，`DEVICE_INDEX=0`，`CUDA_VISIBLE_DEVICES` 与 `DEVICE_UUID` 仅含同一物理 GPU 的 UUID，`REQUIRE_MB=15500`。所有子进程用标准输入运行 `python -B -u -`。五个种子并行，每个种子内部六域串行。开始每个子进程前核对 GPU 空闲容量。控制器覆盖整个进程组，22 小时硬停止，新目录 8 GB 内部停止线。异常只允许在同一时钟内从已验证的阶段恢复，采用未使用的两位控制编号保留原日志。
4. [训练与评估](src/fit.py)复用已有的模型、数据加载、优化和评测函数。每个阶段用新模型实例，只将该域训练参数写入自己的权重文件。每个种子训练结束后，按阶段重建可用分支，真实域编号决定加载哪一组参数。在同一测试批次和阈值下重新前向，直接比对二值预测掩膜。原始预测掩膜只在内存中短暂保留。[记录模块](src/record.py)负责配置、状态与验证。
5. 五个进程均成功退出后，在受控工作目录经标准输入运行 [汇总脚本](src/aggregate.py)。只需 CPU。为比较归档，`SEQUENCE_PATH` 下必须含 D3、D4、D5 的原始测试统计，`PRIOR_PATH` 指向[累积扩展实验](../benchmark_fill_20261214)的受控目录。仅导出 `summary/totals.json`，放到本目录再运行复算脚本。真实域编号是方案 B 的额外信息，不能用本组分数替代未知域编号的测试结果。

公开范围限于代码、协议和汇总数据。患者数据、病例级统计、模型权重、训练日志、环境路径及第三方资源留在受控环境。
