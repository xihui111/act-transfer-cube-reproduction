# 已完成实验的结果与统计证据

本目录保存可直接阅读、绘图或复核的结果摘要与CSV，不包含模型权重或全量轨迹。所有数值来自已完成实验；读取这些文件无需重新训练或评估。

| 文件 | 用途 |
| --- | --- |
| [summary.json](summary.json) | 汇总环境、模型、数据、训练、正式结果、失败变化、benchmark和归档范围 |
| [provenance.json](provenance.json) | 精选文件的原位置、大小和复制后SHA，追溯仓库文件来源 |
| [training/loss.csv](training/loss.csv) | 正式训练的逐更新损失记录 |
| [training/validation.csv](training/validation.csv) | 固定验证采样下的验证记录，用于解释best checkpoint选择 |
| [paired_episodes.csv](paired_episodes.csv) | chunk与时间集成同100初态逐回合配对表 |
| [benchmark_samples.csv](benchmark_samples.csv) | 独立前向微基准的逐次计时样本 |

建议先看summary，再对照配对CSV，最后查看训练曲线和benchmark原始样本。图像版在[assets](../assets/README.md)，统计口径在[结果说明](../docs/RESULTS.md)。

关键口径：三条件为0/100、97/100、100/100；chunk与时间集成配对提升3个百分点，精确双侧McNemar `p=0.25`。策略执行共303回合，即300正式加3调试，旧403为文档计数错误。

前向计时不包含图像传输、CPU聚合与仿真等，不代表端到端50Hz。原始全量轨迹和审计文件在独立大资产归档中；不能把本目录的摘要当作全量归档替代品。

[首页图表来源记录](readme-figures-provenance.json)保存重绘训练曲线和推理延迟分布时的输入SHA、点数、汇总及处理规则；原CSV未改写。
