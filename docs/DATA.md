# 数据生成与字段说明

本任务为`sim_transfer_cube_scripted`。正式数据来自原版脚本专家及关节目标回放，collection_seed=0，保留50条合格示范，每条400步。另1条Day2教学示范不进入正式训练集。

## 质量与身份

合格条件为前400个动作执行后的`max_reward_400 == 4`，同时记录`last_reward_400`。上游额外执行的第401次转换单独记为`extra_replay_reward_401`，不能用它将前400步失败改判成功。正式collection的50条attempt对应episode_0至episode_49。

数据版本为collection清单SHA256：`3388530f5fbd13e94e330308b7c5ce93ec4a42fe2646efcf6b7427cff0e051bb`。正式主文件位于原工作区`outputs/outputs/transfer_cube_v1/`；嵌套`outputs/outputs/outputs/DATA-002/`保存采集清单及辅助副本，不能根据目录名称猜测主数据。

## HDF5结构

| 字段 | 形状 | dtype | 说明 |
| --- | --- | --- | --- |
| observations/qpos | (400,14) | float32 | 动作执行前的关节和夹爪状态 |
| observations/qvel | (400,14) | float32 | 速度记录，当前策略不输入 |
| observations/images/top | (400,480,640,3) | uint8 | RGB，chunk为单帧，无压缩 |
| action | (400,14) | float32 | 绝对关节位置和夹爪目标 |
| rewards | (400,) | float32 | 相应动作执行后的阶段奖励 |
| initial_cube_pose | (7,) | float64 | xyz及wxyz四元数 |

属性包括`sim`、`source_commit`、`attempt_id`、`collection_seed`、`max_reward_400`、`last_reward_400`及`extra_replay_reward_401`。14维排列为左臂6关节、左夹爪、右臂6关节、右夹爪。关节单位rad，夹爪为归一化无量纲量。action不是速度、增量或力矩。

## 划分与统计

固定seed0按完整episode分为40训练与10验证，共16000/4000帧。完整列表见[split.json](../configs/data/split.json)。验证ID为7、39、49、5、14、29、41、33、15、31；不将相邻帧拆到不同集合。

仅训练episode计算qpos和action各14维mean/std，标准差使用`ddof=1`并下限裁至0.01，保存float32。可读数组与来源见[normalization.json](../configs/data/normalization.json)。原`dataset_stats.pkl`随外部资产保存，其`example_qpos(400,14)`是示例轨迹，不是新的归一化向量。

```text
RGB: HWC → B,K,C,H,W → /255
ImageNet标准化: 只在ACTPolicy内部一次
qpos_norm = (qpos - qpos_mean) / qpos_std
action = prediction * action_std + action_mean
```

推理不再加qpos、不重复ImageNet标准化、不额外clip。PKL与checkpoint必须配套。此处展示JSON不替代加载器要求的原PKL文件。

## 文件边界

50条主HDF5约18.44GB，不进入普通Git，恢复索引见[外部资产清单](../artifacts/EXTERNAL_ASSETS.json)。辅助截断副本attempt0002/0037不是正式episode_2/37；后者已通过验收。保留原工作区与封存归档，不在本轮删除或覆盖副本。

100个正式评估初态只随机平面xy，固定z和方向，排除示范和3个调试初态；它们属于测试协议，不参与训练统计。该任务不是六自由度物体位姿泛化测试。
