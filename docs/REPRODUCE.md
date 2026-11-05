# 接手校验与复现路线

此仓库提供可读代码、参数和已完成实验的证据。新clone可进行静态校验；完整历史重放还需仓库外资产、原路径和环境合同。当前未验证干净机器一键训练或重现97/100。本次整理不运行新实验。

## 路线一 阅读与静态检查

取得作者授权后克隆私有仓库。在clone根运行唯一建议立即执行的检查：

```bash
python -B scripts/check_release.py
```

预期退出码0，报告文件清单、SHA、Python语法及本地链接通过。该脚本只用标准库，不导入torch或运行项目Python，不创建仿真、训练、评估或计时。manifest完整性不代表模型语义、GPU运行或新环境复现通过。

先读[交接说明](PROJECT_HANDOFF.md)、[参数](PARAMETERS.md)、[结果](RESULTS.md)，再看[视频](../assets/demo.mp4)。这些资料无需租卡。

## 路线二 恢复已封存资产

完整归档原位置为`D:/ACT-archives/ACT-transfer-cube-full-v1`，含2401个payload文件、20,969,257,951字节。复制和目标全量回读已通过，原件未删移。仓库未包含该20GB归档，也未提供虚构下载地址；需要重放时向作者申请单独传输。

按[EXTERNAL_ASSETS.json](../artifacts/EXTERNAL_ASSETS.json)及归档原清单恢复workspace/cache映射，先核大小和SHA，再检查：

- 正式50个HDF5及collection、split、attempt记录；
- EXP-001的best、统计、配置、来源与manifest；
- 固定100初态、Day5基线结果及Day6恢复审计；
- 本地ResNet18缓存与完整环境；
- 原协议要求的绝对路径、源文件及工具SHA。

不要双击或反序列化不可信PKL/权重。这里的历史大资产应通过作者提供的已核验清单取用。

## 路线三 历史运行环境与合同

历史根为`/home/xihui/ACT-2`，conda环境act，Python3.10.22。依赖记录见[requirements-act.txt](../requirements-act.txt)与[参数页](PARAMETERS.md)：torch2.2.2+cu121、torchvision0.17.2+cu121，MuJoCo2.3.7，dm_control1.0.14，NumPy1.26.4，h5py3.10.0。torch/torchvision需匹配cu121发行源，不能只看不含CUDA后缀的版本号。历史本地渲染为OSMesa，云端训练为V100-SXM2-32GB。

训练入口会定位root/act及root/act/detr；历史环境也保留DETR editable安装。`learning/week1_accelerated/source-contract.json`与入口同目录，缺失会破坏来源核验。旧`.git`不是运行必要条件，48个源文件和资源的正确字节才是合同的一部分。

ResNet18缓存需预先存在，完整SHA为`f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`。正式评估检查缓存，不自动下载；缓存绝对路径也记录在历史协议中。

历史正式评估不是通用搬家读取器：资产表、排除初态来源、基线审计、环境、工具SHA与预检保护表包含原绝对路径。只给新的`--project-root`不会自动迁移合同。应完整恢复原根与依赖，或者建立独立迁移合同并重新预检；不得把修改后的执行器仍冒充原冻结代码。

历史命令仅供审阅，见[RECORDED_COMMANDS.md](../archive/RECORDED_COMMANDS.md)。其中输出目录可能已存在，不应直接再次执行。Day5/6已完成正式结果不需为阅读项目重跑。

## 路线四 开展新实验

采集/训练入口支持`--project-root`，可另建新DATA/EXP。必须先检查新数据、环境和来源，再短训，最后正式训练。正式baseline要求同数据、同profile、同batch的有效短训result及manifest；不能跳过它伪造验收。

相对data/record/out在训练入口中相对project-root解析，且必须位于该root内；旧out拒绝覆盖。`--preflight`直接读取给定路径，使用绝对路径或在项目根运行。collect的`--resume`是续录，不是训练精确恢复；即使存在optimizer文件，也未实现完整RNG/采样/更新状态恢复。

新评估须明确新合同、状态清单、checkpoint、归一化与初态SHA，并先做无回合检查。冻结Day6收尾故障在[已知问题](KNOWN_ISSUES.md)中记录；需要修复时采用新实现版本和新协议，不能改原文件后沿用旧hash。

## 接收验收

接收者应能核对发布manifest、读懂输入输出和统计范围、定位100状态与checkpoint身份、找到外部资产恢复索引，并区分静态检查、历史结果审计和新的完整运行。只有实际完成相应步骤后，才记录“新机器完整复现通过”。
