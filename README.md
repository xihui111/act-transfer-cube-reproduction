# ACT双臂方块转移仿真复现

本项目复现原版ACT，在MuJoCo双臂Transfer Cube任务中完成示范采集、数据检查、云端训练、本地闭环评估、配对失败分析和推理开销测试。作者：陈纪坤。整理日期：2026年11月5日。

上游模型、任务、脚本专家及DETR来自[官方ACT仓库](https://github.com/tonyzhaozh/act)，锁定commit `742c753c0d4a5d87076c8f69e5628c79a8cc5488`。本人工作集中在数据与实验工程、独立评估适配器、执行方式对照、结果审计及交付。项目不包含语言条件VLA、强化学习训练或真机ACT部署。

## 结果

| 条件 | 同100初态成功数 | 每400步模型调用 |
| --- | --- | --- |
| 重建未训练chunk对照 | 0/100 | 4 |
| 训练后chunk | 97/100 | 4 |
| 每步重预测加时间集成 | 100/100 | 400 |

成功指400步内最高阶段奖励达到4，同时保留末步奖励。chunk与时间集成同初态配对有3例从失败转成功，差3个百分点，精确双侧McNemar `p=0.25`，不称统计显著。100个时间集成回合均有首次成功后的奖励回落，因此不能称全程稳定。

![同初态成功率](assets/success-rates.png)

训练采用50条脚本示范、40/10整轨迹划分，FP32、batch8、seed0、10000次更新；best在9900步，验证loss为0.08254009。本地RTX3060 Laptop 6GB固定输入前向微基准median 20.959ms、p95 26.258ms，未包含仿真、图像传输和CPU聚合，不能据此声称端到端50Hz。

## 阅读与演示

- [完整项目交接说明](docs/PROJECT_HANDOFF.md)：做过什么、参数、数据、证据、交接路线。
- [可编辑Word交接文档](docs/ACT项目完整交接说明.docx)与[PDF阅读版](docs/ACT-project-handoff.pdf)。
- [105秒演示视频](assets/demo.mp4)：已有结果制作，无新增实验。
- [目录与关键代码指南](docs/FILE_GUIDE.md)、[数据字典](docs/DATA.md)、[完整参数](docs/PARAMETERS.md)。
- [结果与统计解释](docs/RESULTS.md)、[复现路线](docs/REPRODUCE.md)、[已知限制](docs/KNOWN_ISSUES.md)。
- [结构化结果](evidence/summary.json)、[来源指纹](evidence/provenance.json)、[外部资产清单](artifacts/EXTERNAL_ASSETS.json)。

## 目录

```text
act/          官方48文件及许可证，保持原字节
learning/     12个运行入口、6个检查入口和必要合同
configs/      模型、训练、数据划分、归一化与历史评估协议
evidence/     指标、配对CSV、前向样本、训练曲线与来源指纹
assets/       精选结果图与演示视频
docs/         交接说明和专题文档
artifacts/    仓库外大文件的大小、SHA和恢复路径索引
scripts/      发布目录的纯标准库静态检查
archive/      教学辅助副本及历史参考，不是主流程入口
```

## 安全的首次检查

在仓库根运行：

```bash
python -B scripts/check_release.py
```

该命令只检查发布文件、SHA、Python语法和本地文档链接，不导入Torch、不创建仿真、不执行训练、评估或计时。通过静态检查不等于新机器完整重放已验证。

## 大文件与访问

本仓库为私有项目，通过作者单独授权后访问；仅有链接不代表有访问权限。普通Git中不含HDF5、checkpoint、优化器状态、完整轨迹和全部录像。已校验完整归档为2401个payload文件、20,969,257,951字节，包含50条主HDF5、3份权重和1份优化器状态，由作者按需要私下提供。恢复步骤见[复现说明](docs/REPRODUCE.md)。

历史正式协议含原始绝对路径、环境和SHA，不能仅替换project-root就直接在任意clone中重放。当前发布包承诺资料阅读、代码审阅和静态完整性检查；未宣称干净机器一键训练或重现原成功率。

## 来源与计数

策略评估可追溯总数为303回合，包含300正式及3调试回合。旧交接的403为文档同步误写，本次纠正当前说明，不改原始结果或封存快照。完整训练、评估与微基准结果均来自既有记录，本次整理未启动新实验。

原版ACT与DETR许可证见[第三方来源说明](THIRD_PARTY_NOTICES.md)。新增工程代码的授权须联系作者，不因上游MIT许可证而自动覆盖全部新增内容。
