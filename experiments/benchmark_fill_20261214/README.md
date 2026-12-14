# 六域参数扩展与 LGKD 补跑

[固定协议](协议.md) · [测试结果](结果.md) · [汇总表](tables/summary.csv)

本目录只补两个缺项。Domain-CL 的 ViT-B 使用无框的 SAM 图像编码器和分割头，逐域累积 Q/V LoRA。Class-CL 采用项目的 LGKD + MiB 二维 ResUNet32 适配版。两套评估严格分开。本目录不改动之前的归档或旧排名。

## 从已发布的汇总重建结果

进入本目录，用 Python 3.11 或更高版本执行以下命令，不需要 GPU 和患者数据。

```sh
python3 -B - < rebuild.py
```

[脚本](rebuild.py)从 [domain.json](domain.json) 和 [class.json](class.json) 生成 Markdown 和 CSV。它会复核阶段矩阵、转移量、结构均值、配对差值、更新步数和参数量。每个种子只计一次。原始病例级分数仅保存在受控环境中，因此区间使用受控环境预计算的分位点，不能从公开的均值恢复单例分数。

| 文件 | 内容 |
|---|---|
| [六域逐种子](tables/domain_seeds.csv) | D3、D4、D5、D6 分别为共享 LoRA、加 ER、加 EWC、逐域扩展 |
| [六域分阶段](tables/domain_stages.csv) | 六个固定域，第 0 行是初始模型，第 1 至 6 行是当前阶段验证选择的模型 |
| [六域差值](tables/domain_paired.csv) | 扩展减参照，按种子成对，只有主指标 A-Dice 计算区间 |
| [扩展的训练记录](tables/domain_training.csv) | 各阶段选中轮次、验证 Dice（0–1）、参数量和更新数 |
| [LGKD 逐种子](tables/class_seeds.csv) | 局部任务指标、WCD 和整心各结构的前景体积 Dice |
| [LGKD 分阶段](tables/class_stages.csv) | 全部 30 个已见任务的局部测试读出 |
| [LGKD 梯度记录](tables/class_clipping.csv) | 增量阶段累计更新、裁剪次数和裁剪前最大总梯度范数 |

## 受控复现所需资源

须具备相同版本且有权使用的基准图像、标签、模型权重和历史检查点。公开仓库只提供自写代码、协议和汇总，不提供原始数据、患者标识、逐病例分数、第三方模型、私有日志或主机信息。

- 软件环境使用 PyTorch 2.7.1、CUDA 12.8、cuDNN 9.7.1、NumPy、h5py 和项目依赖。训练与评估均使用同一张支持 BF16 的 RTX PRO 5000 72 GB。
- `ROOT_PATH` 指向受控基准目录。`BUNDLE_DATA` 和 `CL_DATA_ROOT` 指向该目录下的 `data`，其中有 `Domain_Prostate` 和 `MMWHS`。基准快照放在 `experiments/20261026/code`，`REFERENCE_CODE` 指向该位置。旧心脏阶段权重来自同级 `runs` 中的五个相应训练目录。LGKD 训练沿用[本项目已有的实现](../../models/lgkd.py)及其[第三方说明](../../THIRD_PARTY_NOTICES.md)。
- `SEQUENCE_PATH` 指向原六域训练目录，须含 [run.py](../foundation_models_20261201/run.py)、[extra.py](../foundation_models_20261201/extra.py)、[extension_plan.json](../foundation_models_20261201/extension_plan.json)、授权的 SAM 代码及 ViT-B 初始模型。复用原 D3、D4、D5 的测试计数和选中权重信息，以及 D6 第一、二域的检查点和第二域验证日志。第一至三个种子的共享起点在原 `main` 下，第四、五个在 `added` 下。
- `ARCHIVE_PATH` 指向 12 月 13 日的受控测试目录，含[旧评估模块](../class_test_20261213/src)和 `private` 下的独立参照及 LGKD 历史计数。保持 `PYTHONPATH` 搜索顺序为新工作目录的 `src`、原评估模块目录、原 Python 依赖目录。禁止回写旧目录。

## 运行顺序与资源保护

1. 在数据盘建立全新受控目录。复制本目录的 `src`，新建 `weights`、`state`、`logs`、`summary`、`private`、`tmp`、`cache`。将临时目录和缓存指向其中，使用权限掩码 077。从首次准备开始把起始 Unix 秒数写入 `state/start`，全部尝试共用这一时钟。
2. 仅暴露一张物理卡，`DEVICE_UUID` 与 `CUDA_VISIBLE_DEVICES` 使用相同 UUID，`DEVICE_INDEX` 对应物理序号。设置 `CUDA_DEVICE_ORDER=PCI_BUS_ID`、`CUBLAS_WORKSPACE_CONFIG=:4096:8` 和 `PYTHONDONTWRITEBYTECODE=1`。设置 OMP 和 MKL 各 2 个线程、OpenBLAS 1 个线程。启动前核对显存和数据盘容量。此轮子进程启动门限为 15,500 MiB 空闲显存。
3. 用[现有控制器](../class_test_20261213/src/guard.py)在工作目录中经标准输入运行 `python -B -u -`，设置 `BLOCK` 和 `ENTRY` 如下表。按轨道依次运行，必须等该轨道训练成功退出才启动测试。可以串行。实际运行使用两个并发进程共享同一张卡，为第二条队列单独使用 `state/second.lock`，共用同一起点、目录总占用检查、22 小时停止线和 8 GB 停写线。
4. 完成后仅取出 `summary/domain.json` 和 `summary/class.json` 进行复算。历史失败、权重和原始计数保留在受控目录，不覆盖归档文件。

| 轨道 | 训练 BLOCK / ENTRY | 测试 BLOCK / ENTRY |
|---|---|---|
| 六域扩展 | 01 / `continue_domain` | 03 / `eval_domain` |
| 心脏 LGKD | 02 / `continue_class` | 04 / `eval_class` |

## 如何解释这两项补跑

**扩展。** 第一、二域完成后，旧实现把第二域适配器冻结，却仍保留进入冻结状态前的最后一次梯度。旧实现的断言在第三域第一次反传后停止。新实现保留同一断言，封装下一组分支时清空旧梯度。每次扩展核对初始输出，阶段结束时逐张量核对冻结分支是否保持不变，并核对当前域的新分支已经更新。训练与推理均没有人工提示或测试域编号。

**LGKD。** 历史未裁剪的 seed 1 不参与新均值。seed 1 基础任务本来就未启用梯度裁剪，两个增量任务从头按与 seed 3–5 相同的裁剪方案执行。seed 2 的早期数值失败和保护版本的超时均保留。保护版本只保存了前两个完整阶段，本次从第三段开头按完整预算重训。训练按原数据加载器消耗随机数的顺序重建索引。仅用末轮模型测试，未按测试集选模型。前次评测的独立任务参照用于同口径的 RMA，旧版本中的缺测记录保持原样。裁剪是项目的数值适配，不能将其视为原作者原生配置。
