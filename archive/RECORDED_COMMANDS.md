# 固定历史资产的运行命令记录

这是未来明确安排重放时的命令记录，第七天A不执行。现有正式v1目录已存在，不能覆盖。下面重放输出使用v2，但仍读取本次固定训练资产、100状态和原始chunk参考/接受审计；不是为新训练checkpoint提供通用评估。

## 前置条件

在独立机器/WSL完成全部资产恢复，或在原工作区保留所有v1文件；环境与固定路径匹配。先按REPRODUCE.md第1节只读验收。所有v2目标必须不存在，未通过check-only不进入run；不存在自动租卡/启动或自动续跑。

## 3回合debug入口

下列是check-only形式。未来明确启动debug时才将最后一个参数改为--run，不能同时给两个开关。每回合400步/chunk100，共12次调用，成功率不能混入正式分母。

```text
MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa MPLBACKEND=Agg \
python -u learning/day05_evaluate.py \
  --checkpoint outputs/outputs/outputs/EXP-001/policy_best.ckpt \
  --config outputs/outputs/outputs/EXP-001/config_resolved.json \
  --stats outputs/outputs/outputs/EXP-001/dataset_stats.pkl \
  --output-dir outputs/EVAL-DEBUG-D7-REPLAY-v2 \
  --episodes 3 --max-steps 400 --mode chunk \
  --initial-state-seed 50000 --policy-seed 0 \
  --check-only
```

## 100状态和未训练对照的准备入口

现有资产已经存在，当前只读检查：

```text
python learning/day05_prepare_formal.py states \
  --output-dir outputs/EVAL-STATES-D5-TEST-v1 --check-only
python learning/day05_prepare_formal.py baseline \
  --output-dir outputs/BASELINE-D5-UNTRAINED-SEED0-v1 \
  --states-dir outputs/EVAL-STATES-D5-TEST-v1 --check-only
```

历史首次准备使用--prepare，states先于baseline；baseline会在CPU构造/保存模型，即使不做前向也不是纯文件检查。不要在已恢复v1目录上重复prepare。

## 正式chunk重放记录

以下为未来真实run形式，A不执行；首次检查应将--run替换为--check-only。输出均为新v2，但条件/权重/状态与历史相同。

```text
MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa MPLBACKEND=Agg \
python -u learning/day05_evaluate_formal.py \
  --condition untrained_reinitialized_seed0 \
  --output-dir outputs/EVAL-D5-UNTRAINED-CHUNK-100-v2 \
  --episodes 100 --max-steps 400 --mode chunk --run
MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa MPLBACKEND=Agg \
python -u learning/day05_evaluate_formal.py \
  --condition trained_best \
  --output-dir outputs/EVAL-D5-TRAINED-CHUNK-100-v2 \
  --episodes 100 --max-steps 400 --mode chunk --run
```

完成后day05_check_formal_results.py指向相应v2和condition，只读检查。v1是既有接受基线，不因新尝试好坏而删掉或替换。不会承诺新设备上的逐比特行为与成功数完全相同。

## 时间集成重放记录

直接读取已恢复的PROTOCOL-D6-AGG-v1；其中baseline仍指原trained chunk v1，不把新v2冒充原接受参考。未来明确run前也先改为check-only验证。

```text
MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa MPLBACKEND=Agg \
python -u learning/day06_evaluate_temporal.py \
  --states-dir outputs/EVAL-STATES-D5-TEST-v1 \
  --baseline-run outputs/EVAL-D5-TRAINED-CHUNK-100-v1 \
  --protocol-dir outputs/PROTOCOL-D6-AGG-v1 \
  --output-dir outputs/EVAL-D6-TRAINED-TEMPORAL-100-v2 \
  --episodes 100 --max-steps 400 --mode temporal_agg \
  --temporal-decay 0.01 --run
```

冻结入口仍有第275行收尾错误；不能把它写成无异常退出的流程。若完整100回合保存后出现同一已知错误，day06_check_results.py指向v2并加--audit-finalization-failure做完整离线核验，其他错误仍拒绝。若需要修复版正常收尾，应另建实现/协议版本并先测整个execute分支，不修改旧版后沿用旧SHA。

## 独立前向重放记录

```text
python -u learning/day06_benchmark_forward.py \
  --output-dir outputs/BENCH-D6-FORWARD-v2 \
  --warmup 20 --samples 100 --run
```

这不是仿真回合；完成后使用--check-results outputs/BENCH-D6-FORWARD-v2。复测的硬件/功耗/背景负载应记录，不反复挑最快一次。第七天A只检查这些命令语法，不执行它们。
