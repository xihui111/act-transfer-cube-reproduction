# 目录与关键文件阅读指南

整理采用新发布副本，原实验根`/home/xihui/ACT-2`、封存交付和大文件归档保持原位。仓库用途是项目交接、代码审阅、证据查阅和后续另建实验，不把全部历史输出推入Git。

## 核心目录

| 位置 | 存放内容 | 使用方式 |
| --- | --- | --- |
| act/ | 官方48个模型、任务、专家、资源和许可证文件 | 原字节保留，先读policy.py和detr/models/detr_vae.py |
| learning/ | 12个运行Python、6个检查Python、必要JSON合同 | 保留同层导入与原相对路径 |
| configs/ | 模型、完整原训练配置、数据划分、可读归一化、原评估协议 | 参数和合同入口，不当作任意机器通用协议 |
| evidence/ | 结构化结果、训练CSV、配对和基准样本、来源SHA | 从摘要追溯记录 |
| assets/ | 结果图、精选画面和105秒演示 | 阅读无需下载权重 |
| docs/ | 完整说明、数据、参数、统计、恢复路线和限制 | 交接文档主体 |
| artifacts/ | EXTERNAL_ASSETS.json | 定位仓库外大文件及恢复映射 |
| scripts/ | check_release.py | 标准库静态检查，不执行项目代码 |
| archive/ | 教学辅助副本、历史命令及索引 | 参考资料，非主流程 |

## 关键入口的阅读顺序

1. [项目交接说明](PROJECT_HANDOFF.md)：范围与结果，再看演示。
2. [模型配置](../configs/model.json)、[数据统计](../configs/data/normalization.json)：输入输出、尺度与预处理。
3. [act_week1.py](../learning/week1_accelerated/act_week1.py)：合格数据、整轨迹划分、训练验证和输出合同；[source-contract.json](../learning/week1_accelerated/source-contract.json)必须随入口保存。
4. [ACTPolicy](../act/policy.py)、[DETRVAE](../act/detr/models/detr_vae.py)：训练重建与KL，推理z=0，动作头实现。
5. [正式评估](../learning/day05_evaluate_formal.py)、[共同协议](../learning/day05_formal_common.py)：同100状态、对照、反标准化和结果保存。
6. [时间集成](../learning/day06_temporal_aggregation.py)、[执行器](../learning/day06_evaluate_temporal.py)：对齐候选、权重、buffer、逐步追踪。
7. [配对比较](../learning/day06_compare_results.py)与evidence：配对、失败状态和证据边界。
8. [前向基准](../learning/day06_benchmark_forward.py)：固定输入、warmup、CUDA同步及计时边界。

6个检查Python保留在learning目录，未移动成tests，因为同层import及项目根推导会受影响。原源码不因代码排版、改名或行尾转换而改变；发布manifest验证复制字节。

## 原始大目录的含义

| 原项目相对位置 | 内容与优先级 |
| --- | --- |
| outputs/outputs/transfer_cube_v1/ | 正式50个主HDF5，约18.44GB，最高优先级 |
| outputs/outputs/outputs/DATA-002/ | collection/split/attempts及辅助采集记录 |
| outputs/outputs/outputs/EXP-001/ | best/last/optimizer、统计、配置、训练日志 |
| outputs/EVAL-STATES-D5-TEST-v1/ | 固定100初态与身份记录 |
| outputs/EVAL-D5-*及EVAL-D6-* | 正式轨迹、视频、末帧、日志，不移动 |
| outputs/ANALYSIS-*及BENCH-* | 配对、审计和微基准证据 |
| deliverables/ | 已封存轻量包与报告；职业材料不进入本仓库 |
| data/day02_demo_raw/ | 单条教学示范，非正式50条 |
| docs/及旧教学脚本 | 日更、备份、学习记录；主说明已重写精选 |

原outputs约38.32GB含辅助重复副本，完整正式归档约20.97GB。目录嵌套是历史回传布局，不在本轮“扁平化”原路径，以免破坏冻结合同。

## 次要材料如何处理

教学、旧准备脚本等按[archive说明](../archive/README.md)另存参考副本。它们移动后路径依赖可能失效，不承诺可直接运行。原件不删不移；正式数据、best和证据不因“整理”而改写。简历、JD、联系方式、账单、SSH配置和整个环境不属于项目仓库内容。

后续新实验应另建输出目录和协议，先检查再执行；不要覆写既有run或只改冻结代码却沿用旧SHA。
