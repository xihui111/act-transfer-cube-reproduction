# 模型参数与实验协议

本目录提供可直接阅读的配置和数据身份记录。它帮助接手者确定“训练了什么模型、用了哪些数据、怎样归一化、在哪100个状态上比较”。这里的JSON是参数或记录，打开文件不会启动模型。

| 文件 | 内容 |
| --- | --- |
| [model.json](model.json) | ResNet18、top相机、chunk100、hidden512、FF3200、编码4层、配置解码7层、8头、KL权重10等模型设置 |
| [training/config_resolved.original.json](training/config_resolved.original.json) | 原训练配置，含seed0、batch8、10000更新、划分及48文件来源SHA |
| [data/split.json](data/split.json) | 50条示范按完整episode划分的40训练与10验证编号 |
| [data/normalization.json](data/normalization.json) | 从已验收统计导出的可读14维均值与标准差 |
| [data/normalization_provenance.original.json](data/normalization_provenance.original.json) | 归一化统计的数据来源记录 |
| [evaluation/initial_states.json](evaluation/initial_states.json) | 三个正式条件共用的100初态清单 |
| [evaluation/day05-protocol.original.json](evaluation/day05-protocol.original.json) | 未训练与训练后chunk的历史评估协议 |
| [evaluation/day06-protocol.original.json](evaluation/day06-protocol.original.json) | 每步重预测加时间集成的历史评估协议 |

建议先读model，再读split和normalization，最后读100初态与评估协议。完整解释见[参数说明](../docs/PARAMETERS.md)与[数据字典](../docs/DATA.md)。

原配置与协议的副本保留原字节，部分字段使用历史绝对路径。它们用于追溯原实验，不能直接作为任意新机器的通用配置；新实验需独立输出与合同，不能覆盖原结果。
