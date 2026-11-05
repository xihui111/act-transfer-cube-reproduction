# ACT Day 3 加速包：50条合格示范 + 较大配置200次更新

更新：2026-10-30。此前V100真实单示范10次更新通过，loss92.453→48.338、重载通过。现在扩大数据与模型配置；不继续在同一条轨迹上反复跑来代替数据准备。

## 上传后运行

把ACT-day03-fast.tar.gz上传到云端/root（其他目录也可，按实际改脚本路径）。先确认实例剩余时长；不自动续租或关机。首次目标最多30分钟采集+20分钟短训，单回合/验证/保存可能有少量额外开销；这不是停止平台计费功能。

```bash
cd /root
tar -xzf ACT-day03-fast.tar.gz
source /root/act_week1_v100/ACT-2/cloud_paths.sh
(
  set -euo pipefail
  mkdir "$ACT_PROJECT_ROOT/outputs/DAY03-PIPELINE"
  /home/vipuser/miniconda3/envs/act/bin/python -u \
    /root/ACT-day03-fast/act_week1.py all \
    --project-root "$ACT_PROJECT_ROOT" \
    --backend egl --target 50 --steps 200 --batch 8 \
    --collect-minutes 30 --train-minutes 20 \
    2>&1 | tee "$ACT_PROJECT_ROOT/outputs/DAY03-PIPELINE/run.log"
)
```

默认新目录：data/transfer_cube_v1、outputs/DATA-002、outputs/EXP-000。已有同名数据/训练目录就停止，不覆盖。不要把新目录指向已有day02_demo_raw。

## 数据质量与采集记录

沿用原版PickAndTransferPolicy和record_sim_episodes.main，源码不改。运行时只省去angle/vis两个未使用视角渲染，保留top和专家需要的完整状态；物理、控制命令和训练数据配对不变。

每次采集先固定seed=base_seed+attempt，记录初始方块位姿和所有回放奖励。上游仍执行401次关节回放；本工具明确只用前400次转换奖励判定成功，额外第401次奖励单独记录，不计入资格。

合格规则：qpos/qvel/action均(400,14) float32且全有限；top(400,480,640,3) uint8，关键帧非空；保存7维初始位姿；前400次reward最高达到4。最后一步奖励也保存。reward4是仿真阶段判据，不是真机成功证明。

每个尝试保存在outputs/DATA-002/attempt_XXXX/，包含原始HDF5和record.log（异常另有error.txt）。失败保留，不计入50。合格文件以硬链接登记到data/transfer_cube_v1/episode_N.hdf5，不额外复制图像数据；同一实例项目内目录应在同一文件系统。

默认最多150次尝试、目标50条、30分钟上限。检查磁盘可容纳尝试上限，约需60GB空闲；成功50条原始图像约18.4GB，失败尝试也占空间。每次尝试结束更新collection.json和attempts.jsonl，source-contract.json校验核心官方源码未变。

时间到或合格不足50时停止，不自动进入训练。继续同一份采集时运行（保留原目录，显式resume）：

```bash
/home/vipuser/miniconda3/envs/act/bin/python -u /root/ACT-day03-fast/act_week1.py collect \
  --project-root "$ACT_PROJECT_ROOT" --backend egl --target 50 --resume \
  --collect-minutes 30
```

若已到150次仍不足，先看失败记录，不盲目增加尝试。重传不同版本脚本后不能混用旧采集resume，源契约不同会拒绝。

## 划分与归一化

达到50条后，用seed0按整条episode固定40训练/10验证，写outputs/DATA-002/split.json。仅这40条训练episode拟合qpos/action均值与标准差，下限1e-2；验证数据不参与拟合。训练前重新核对合格文件hash与manifest，禁止文件被换掉。

原版load_data先用全部episode统计、且依赖constants.py的占位目录；本入口绕开该段数据编排，但仍使用官方EpisodicDataset与ACTPolicy。源码保持原样。源代码/配置/数据hash均进入记录。

## 本次训练量

| 项目 | 之前单示范检查 | 本次配置短训 |
| --- | ---: | ---: |
| 数据 | 1条，无验证 | 50合格条，40/10 |
| 更新数 | 10 | 200 |
| batch | 1 | 8 |
| chunk | 10 | 100 |
| hidden | 128 | 512 |
| feedforward | 512 | 3200 |
| encoder / decoder参数 | 1 / 1 | 4 / 7 |
| 学习率 | 1e-4 | 1e-5 |

保持FP32、top原480×640、KL权重10、ResNet18。V10032GB大配置尚需这次实际验收；不按小配置364MiB线性外推显存。运行前先检查训练路径和磁盘。200次更新在batch8、40训练episode下约40个epoch；每个epoch每episode随机取一个起点，并非遍历全部帧。

验证每100次更新进行一次，加上更新前0和最后一步。验证按固定顺序/固定随机种子，每条验证episode取一个可复现起点，记录采样定义；验证loss不是闭环成功率。只用验证loss选policy_best，不用测试状态挑模型。

输出outputs/EXP-000：config_resolved.json、environment_snapshot.json、dataset_stats.pkl、normalization_provenance.json、loss.csv、validation.csv、policy_best.ckpt、policy_last.ckpt、optimizer_state.pt、result.json和manifest.json。manifest实际回读CSV并核对更新计数，保存文件hash。每100步和退出时保存last；达到时间上限保留实际更新数，不伪填200。中断或错误保留现场。

权重采用原ACTPolicy的state_dict格式，统计量配套保存。已保存优化器供追踪，但没有实现精确断点续训，不直接承诺恢复相同数据序列。长训练从固定seed的新目录重新开始；200步是前置配置验证，不冒充完整基线。

## 仅重跑训练

采集已经完成但训练未跑完/需要改batch时，复用合格数据，改一个全新训练输出目录：

```bash
/home/vipuser/miniconda3/envs/act/bin/python -u /root/ACT-day03-fast/act_week1.py train \
  --project-root "$ACT_PROJECT_ROOT" --steps 200 --batch 8 \
  --out outputs/EXP-000-02 --train-minutes 20
```

若OOM，可在新目录尝试batch4并记录改变，不能把batch4仍说成相同epoch/更新量。当前输出不覆盖。正常完成result.json应status=passed、actual_updates=200、reload_verified=true，manifest.counter_consistent=true；保存训练/验证loss、耗时与显存后，再确定长训练量。

## 更长基线（不要和all命令一起自动启动）

200步配置短训通过后，按速度、平台剩余时长与费用检查，再由用户执行：

```bash
/home/vipuser/miniconda3/envs/act/bin/python -u /root/ACT-day03-fast/act_week1.py train \
  --project-root "$ACT_PROJECT_ROOT" --kind baseline \
  --steps 10000 --batch 8 --train-minutes 90 \
  --preflight "$ACT_PROJECT_ROOT/outputs/EXP-000/result.json" \
  --out outputs/EXP-001
```

该入口要求前置短训通过至少200步且数据版本、模型profile和batch一致，不会直接从1条示范启动。batch8时10000次约2000epochs；90分钟上限只是进程运行界限，可能到时未完成，要如实记录actual_updates。速度投影是粗估，不能保证90分钟足够。先看200步结果再决定，不自动续租。

## ISSUE-001、预算与验证范围

旧Day1脚本/CSV/metrics/checkpoint保持原样，10次日志与3次旧元数据的不一致另写审计；新入口通过实际optimizer步数、CSV回读行数和manifest对齐。正式基线前需要这次200步计数验收，不能仅因交付脚本而声称旧记录已改正。

现有result.json证明V100单示范10步通过；本工具采集与训练仅在本地用2条新示范、tiny配置2步检查接口和重载，不能作为V100较大配置200步或50条数据的完成证据。还做了训练集统计排除验证异常值的检查。用户云端产物仍待回传审计。

按已报告1.25元/小时，实际运行多久记多久，保留盘费另计；400元总上限、环境40元和累计300停止新探索不变。训练/验证通过也不等于搬运成功率，闭环评估仍在后续独立协议里进行。脚本不操作租卡、续费、关机或清盘。
