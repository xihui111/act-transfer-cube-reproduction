# ACT官方模型与仿真源码

本目录保存原版ACT的模型、MuJoCo任务、脚本专家和机器人资源。上游为[tonyzhaozh/act](https://github.com/tonyzhaozh/act)，锁定commit `742c753c0d4a5d87076c8f69e5628c79a8cc5488`。

原版48个文件保持原字节；这份目录指南是额外的项目说明，不覆盖上游[README](README.md)。本项目的数据与评估工程入口另放在[learning](../learning/README.md)。

| 文件或目录 | 具体内容 |
| --- | --- |
| [policy.py](policy.py) | ACTPolicy接口、图像标准化、训练损失与推理调用 |
| [detr/models/detr_vae.py](detr/models/detr_vae.py) | ACT使用的变分编码器与动作块预测实现 |
| [detr/models/transformer.py](detr/models/transformer.py) | Transformer编码器和解码器组件 |
| [sim_env.py](sim_env.py) | 关节控制仿真、观测和任务奖励 |
| [scripted_policy.py](scripted_policy.py) | 生成示范的脚本专家策略 |
| [constants.py](constants.py) | 仿真周期、任务和机器人相关常量 |
| [assets/](assets/) | MuJoCo XML场景、机械臂配置和STL网格 |

建议先读[完整交接说明](../docs/PROJECT_HANDOFF.md)的输入输出与归一化，再读policy、DETR模型和仿真任务。仅打开这些文件不会运行实验；不要把阅读上游命令等同于已经恢复本项目资产和环境。

ACT与DETR许可证分别保留在[LICENSE](LICENSE)和[detr/LICENSE](detr/LICENSE)，来源及新增代码授权范围见[第三方说明](../THIRD_PARTY_NOTICES.md)。
