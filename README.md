# ACT 双臂方块转移仿真复现

在MuJoCo双臂操作场景中，使用ACT从脚本专家示范学习方块抓取与交接，完成**数据采集 → 云端训练 → 本地闭环评估 → 失败分析 → 推理开销测试 → 项目交付**。

作者：陈纪坤。任务：`sim_transfer_cube_scripted`。本仓库为私有的项目交接与代码审阅版本，更新于2026年11月5日。

**本批结果**：50条正式示范，40/10整轨迹划分；V100上完成10000次参数更新；同100固定初态下，重建未训练对照 **0/100**、训练后chunk **97/100**、每步重预测加时间集成 **100/100**。本次文档与图表更新没有新增训练、回合或计时。

[完整交接说明](docs/PROJECT_HANDOFF.md) · [可编辑Word](docs/ACT项目完整交接说明.docx) · [PDF阅读版](docs/ACT-project-handoff.pdf) · [105秒演示](assets/demo.mp4) · [私有分享与下载教程](docs/SHARING_GUIDE.md)

## 项目做什么

机器人每一步接收顶视RGB图像和14维关节及夹爪状态，预测后续100步的动作目标，再由仿真执行。ACT把一段动作作为一个预测单元，适合学习具有连续阶段的操作过程。项目重点是完整跑通流程，并比较两种执行方式的结果与模型调用开销。

| 执行方式 | 当前观测何时重新输入模型 | 一个400步回合的模型调用 | 执行动作怎样得到 |
| --- | --- | --- | --- |
| Chunk | 每100步 | 4次 | 依次执行本次预测的100个动作 |
| 每步重预测加时间集成 | 每一步 | 400次 | 对指向当前时刻的多个历史预测加权融合 |

两种训练后条件使用同一checkpoint、归一化统计和100初态。时间集成设置为chunk100、`k=0.01`，候选按旧到新排序后赋予 `exp(-0.01×rank)` 权重，保留原版旧候选权重较大的约定。详见[结果说明](docs/RESULTS.md)。

## 完整流程

![ACT数据 训练 评估与交付的完整流程](assets/project-workflow.png)

<details>
<summary>查看可编辑流程图源码</summary>

```mermaid
flowchart TD
    A[MuJoCo双臂场景与脚本专家] --> B[50条合格示范 每条400步]
    B --> C[按整轨迹划分 40训练与10验证]
    C --> D[仅训练集拟合归一化统计]
    D --> E[V100训练ACT 10000次更新]
    E --> F[按验证loss选择best 第9900步]
    F --> G[固定100测试初态与评估协议]
    G --> H[重建未训练对照 0/100]
    G --> I[训练后chunk 97/100]
    G --> J[每步重预测加时间集成 100/100]
    H --> K[结果审计与同初态配对分析]
    I --> K
    J --> K
    K --> L[失败状态对照 推理微基准 文档视频与归档]
```

</details>

正式示范以前400次动作执行后的最高阶段奖励达到4判定合格；上游额外执行的第401次回放转换单独记录，不用于改变前400步的判定。数据按完整轨迹划分，统计仅用训练集拟合。详见[数据字典](docs/DATA.md)。

## 我的工作与上游来源

| 范围 | 已完成工作 |
| --- | --- |
| 环境与训练 | WSL2与CUDA检查、离屏渲染、智星云V100环境、短训与正式训练组织、资产回传与验收 |
| 数据工程 | 示范质量检查、整轨迹划分、train-only统计、HDF5字段与数据版本追踪 |
| 评估工程 | 独立适配器、未训练对照、固定初态协议、预处理审查、逐步轨迹与完整性检查 |
| 结果分析 | 同初态配对统计、原失败状态变化、时间集成候选和权重追踪 |
| 性能与交付 | 固定输入前向微基准、异常保存结果离线审计、演示与交接说明、完整归档回读 |

模型、Transformer/DETR组件、任务、脚本专家和机器人资源来自[原版ACT](https://github.com/tonyzhaozh/act)，锁定commit `742c753c0d4a5d87076c8f69e5628c79a8cc5488`。48个上游文件保持原字节。项目定位为仿真复现与实验工程，不把上游模型写作原创方法，也不包含语言条件VLA、强化学习训练或真机ACT部署。

## 结果与证据

### 同100初态的闭环结果

| 条件 | 成功数 | 95% Wilson区间 | 末步奖励为4 |
| --- | --- | --- | --- |
| 重建未训练chunk对照 | 0/100 | 0%–3.70% | 0/100 |
| 训练后chunk | 97/100 | 91.55%–98.97% | 97/100 |
| 每步重预测加时间集成 | 100/100 | 96.30%–100% | 100/100 |

主成功判据是第1–400次动作执行后的最高奖励达到4，另记末步奖励。测试初态只随机方块平面x/y，高度与姿态固定；结论限定在单任务、单训练seed和这100个状态。

![同100状态下两种训练后执行方式的成功率与95% Wilson区间](assets/success-rates.png)

图中只比较两种训练后执行方式。两者均成功97例，仅时间集成成功3例，没有仅chunk成功的例子；成功率差为 **+3个百分点**，精确双侧McNemar **p=0.25**。这是描述性改善，不称统计显著；每步重预测与聚合同时改变，尚未单独消融其贡献。

逐状态记录：[配对CSV](evidence/paired_episodes.csv)；完整解释：[结果说明](docs/RESULTS.md)。

### 原3个失败状态的变化

![初态021 040 061的两种执行方式奖励轨迹](assets/recovered-state-rewards.png)

chunk中失败的021、040、061在新执行方式下均达到奖励4，首次达到的动作步分别为288、218、292。所有100个时间集成回合在首次奖励4后都有奖励回落，不能据此称全程稳定；奖励与顶视画面也不足以断定夹爪力、碰撞或滑落等物理根因。

关键帧：[状态021](assets/state-021-comparison.png) · [状态040](assets/state-040-comparison.png) · [状态061](assets/state-061-comparison.png)。[演示视频](assets/demo.mp4)为105秒、1280×720、25fps、带字幕和模式标签、无音轨。

### 训练是否收敛

![已有EXP-001训练与验证loss曲线](assets/training-curve.png)

左图保留10000个训练记录，并显示不重叠100次更新的均值；右图保留101个验证点，包括第0步。两图纵轴均为对数尺度，以容纳初始高loss。best在 **9900** 步，验证loss为 **0.08254009**。loss是重建与KL目标，不能代替闭环成功率。

来源：[训练CSV](evidence/training/loss.csv)、[验证CSV](evidence/training/validation.csv)。图由既有CSV重绘，没有重新训练。

### 单次推理前向需要多久

![已有100次前向测量的延迟分布](assets/forward-latency.png)

| 条件或指标 | 实际记录 |
| --- | --- |
| 硬件与设置 | RTX3060 Laptop 6GB，FP32，batch1，关闭TF32，eval/inference_mode，z=0 |
| 样本 | 固定已保存视频首帧及对应qpos，20次预热＋100次测量 |
| Median / P95 | 20.959ms / 26.258ms |
| 计入 | ACTPolicy调用、内部标准化、Python调度、CUDA完成同步 |
| 不计入 | 模型加载、外部预处理、输入输出传输、CPU聚合、仿真、渲染与写盘 |

图中的20ms是仿真控制间隔参考线；这里测的是前向微基准，不是端到端控制耗时、实时截止期验收或回合实际耗时。P95是延迟分位数，不是95%置信区间。来源：[100个已有样本](evidence/benchmark_samples.csv)；[重绘脚本](scripts/plot_readme_figures.py)与[图表来源指纹](evidence/readme-figures-provenance.json)。

## 关键参数

| 类别 | 本项目设置 |
| --- | --- |
| 输入 | top RGB `480×640×3`；14维关节/夹爪状态；图像张量 `B×K×C×H×W` |
| 输出 | `100×14`绝对关节与夹爪目标；机械臂关节单位rad，夹爪为归一化通道 |
| 模型 | ResNet18，hidden512，FF3200，encoder4，配置decoder7，8头，KL权重10 |
| 数据与训练 | 50示范，40/10划分，seed0，batch8，FP32，AdamW，lr/lr_backbone均1e-5，10000次更新 |
| 评估 | 初态seed60000，policy_seed0，100状态，每回合400步，DT=0.02s |
| 环境 | WSL2 Ubuntu22.04，Python3.10.22，torch2.2.2+cu121，torchvision0.17.2+cu121，MuJoCo2.3.7，dm_control1.0.14 |
| 设备 | 云端V100-SXM2-32GB训练；本地RTX3060 Laptop 6GB评估及前向微基准 |

上游decoder保留stack后取 `[0]` 的动作头行为，本项目保持原实现；不能仅按配置层数推断动作头使用哪层输出。完整参数、预处理与实现边界见[参数说明](docs/PARAMETERS.md)。

## 目录导航

首页文件列表中间一列是“最后一次提交说明”，后续更新时会变化。下表和每个目录的说明页提供固定阅读导航。

| 目录与说明 | 存放内容 | 建议先看 |
| --- | --- | --- |
| [act](act/DIRECTORY_GUIDE.md) | 官方模型、仿真任务、专家、机器人资源和许可证 | `policy.py`、`detr/models/detr_vae.py` |
| [learning](learning/README.md) | 采集训练、独立评估、时间集成、统计与检查入口 | `week1_accelerated/act_week1.py` |
| [configs](configs/README.md) | 模型、原训练配置、划分、归一化和100初态 | `model.json`、`data/`、`evaluation/` |
| [evidence](evidence/README.md) | 指标汇总、训练日志、逐状态配对和计时样本 | `summary.json`、`paired_episodes.csv` |
| [assets](assets/README.md) | 演示、成功率、失败轨迹、训练曲线和推理延迟图 | `demo.mp4`与本页图表 |
| [docs](docs/README.md) | 完整交接、参数、数据、结果、复现与私有分享教程 | `PROJECT_HANDOFF.md` |
| [artifacts](artifacts/README.md) | 仓库外数据、权重、缓存和轨迹的恢复索引 | `EXTERNAL_ASSETS.json` |
| [scripts](scripts/README.md) | 发布完整性检查与已有CSV图表重绘 | `check_release.py` |
| [archive](archive/README.md) | 教学、云端配置、归档工具等辅助参考副本 | 先读说明，历史脚本不作主入口 |

原实验目录和完整归档保留原位；仓库采用精选复制。次要材料集中在archive，没有移动或删除原件。

## 接手与下载

**只了解成果**：本页 → 演示 → [完整交接](docs/PROJECT_HANDOFF.md)。

**需要理解代码**：[文件指南](docs/FILE_GUIDE.md) → 数据与参数 → 训练入口 → 评估适配器 → 配对分析。

**需要下载或分享**：先看[私有分享与接收教程](docs/SHARING_GUIDE.md)。对方接受邀请并登录后，可以浏览、`Code → Download ZIP`，或完成命令行认证后克隆。当前个人账号私有仓库协作者拥有读写权限，不能单独设为只读。

已授权接收者完成Git认证后，在新的独立目录克隆：

```bash
git clone --branch main https://github.com/xihui111/act-transfer-cube-reproduction.git act-transfer-cube-review
cd act-transfer-cube-review
python -B scripts/check_release.py
```

检查使用Python3.10或以上，仅核文件、SHA、来源、语法和内部链接，不导入模型，不创建仿真，不启动训练、评估或计时。预期为 `RELEASE_CHECK_PASSED`。没有Python也能直接阅读文档、图表和视频。

## 大文件与完整复现范围

仓库不包含HDF5、checkpoint、优化器状态、完整轨迹和全部录像。完整归档为 **2401个payload文件、20,969,257,951字节**，原位置 `D:/ACT-archives/ACT-transfer-cube-full-v1`，包含50条主HDF5、3份权重和1份优化器状态，复制及全量回读已通过。需要时由作者单独私下提供，没有另设公开下载地址。

恢复入口：[外部资产清单](artifacts/EXTERNAL_ASSETS.json)与[复现说明](docs/REPRODUCE.md)。历史正式协议包含原始绝对路径、代码SHA、环境与基线审计引用；只更换project-root不能自动迁移。新clone可以阅读、审阅和静态检查，干净机器一键重现原成功率尚未验证。

## 已知问题与来源

- Day6原进程保存100回合后因收尾类型错误退出；独立审计接受完整的保存轨迹，原summary及失败状态未伪装改写。见[已知问题](docs/KNOWN_ISSUES.md)。
- 可追溯策略评估共303回合，即300正式＋3调试。旧403为历史文档同步误写，当前口径已纠正，封存快照保留。
- 单任务与单训练seed的结果，不外推跨任务或六自由度泛化；未验证精确断点续训与新机器完整运行恢复。

上游许可证见[第三方来源](THIRD_PARTY_NOTICES.md)，新增工程代码的对外授权联系作者。仓库保持private，本轮没有添加协作者、联系第三方或启动新实验。
