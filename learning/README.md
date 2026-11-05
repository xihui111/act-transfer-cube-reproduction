# 数据训练与独立评估工程

本目录保存本项目的核心工程入口：12个运行Python、6个检查Python，以及训练入口所需的来源合同。它们承担数据采集、训练组织、固定初态评估、结果复核、配对分析和前向微基准。

| 阅读阶段 | 关键文件 | 负责什么 |
| --- | --- | --- |
| 数据与训练 | [week1_accelerated/act_week1.py](week1_accelerated/act_week1.py) | 正式示范采集、数据检查、训练与验证 |
| 来源合同 | [week1_accelerated/source-contract.json](week1_accelerated/source-contract.json) | 记录并核对原版48文件身份，需与训练入口同目录 |
| 评估准备 | [day05_prepare_formal.py](day05_prepare_formal.py) | 正式100初态与未训练对照的准备和检查 |
| chunk评估 | [day05_evaluate_formal.py](day05_evaluate_formal.py)、[day05_formal_common.py](day05_formal_common.py) | 固定协议的正式评估与共用检查逻辑 |
| 时间集成 | [day06_temporal_aggregation.py](day06_temporal_aggregation.py)、[day06_evaluate_temporal.py](day06_evaluate_temporal.py) | 候选动作对齐、加权和每步来源追踪 |
| 结果复核 | [day06_check_results.py](day06_check_results.py) | 核对保存的轨迹与结果，包括已知收尾故障的独立审计 |
| 配对分析 | [day06_compare_results.py](day06_compare_results.py) | 同100初态的成功变化、统计与失败状态对照 |
| 推理开销 | [day06_benchmark_forward.py](day06_benchmark_forward.py) | 固定输入的单次ACT前向计时与检查 |

[day05_evaluate.py](day05_evaluate.py)是3回合调试入口；正式统计与检查还包括[day05_analyze_formal_results.py](day05_analyze_formal_results.py)和[day05_check_formal_results.py](day05_check_formal_results.py)。

以`check_day05_`或`check_day06_`开头的6个文件是工程检查入口，保留原位置以满足同层导入约定。教学与旧交付辅助副本集中在[archive](../archive/README.md)。

建议按“训练入口 → 正式协议 → chunk → 时间集成 → 配对 → benchmark”阅读。历史正式协议包含绝对路径和SHA；不要仅因下载代码就直接启动评估。先读[复现路线](../docs/REPRODUCE.md)与[已知问题](../docs/KNOWN_ISSUES.md)，取得大资产并完成相应预检后再安排运行。
