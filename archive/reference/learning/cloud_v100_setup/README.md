# ACT V100 配置包

目标：Ubuntu22.04云主机，独立act/Python3.10环境，torch2.2.2+cu121；只自动配置和验收，不启动训练、不管理实例或费用。用户已自行租卡并连接，当前报价1.25元/小时、租期约2小时、保留磁盘；实际账单待核验。

## 最省步骤的用法

上传整个 `ACT-v100-ready.tar.gz` 到云主机。该文件已包含三个准备好的代码/数据/骨干缓存包，无需再分别上传。

在云端的上传目录运行：

```bash
tar -xzf ACT-v100-ready.tar.gz
cd ACT-v100-ready
python3 setup_v100.py --resume-existing
```

默认项目位置为 `$HOME/act_week1_v100/ACT-2`，日志为 `$HOME/act_week1_v100/setup-logs/日期时间/`。如果这个文件夹名已用于别的工作，用 `--workspace "$HOME/act_week1_v100_run02"` 指定新位置。脚本不覆盖不同内容的文件；应确认所用home位于本次保留的系统盘。

`--resume-existing` 允许补齐你刚按前一步新建的act环境：只接受Python3.10以及不存在或完全匹配的torch/torchvision版本；不接受base、Python3.12或Torch2.5环境，不删除已有环境。若云端act里有其他实验成果，不使用该标志，可改用 `--env-name act_v100` 新环境。

若conda尚未初始化，脚本会尝试CONDA_EXE和常见Anaconda路径；仍未找到时，把 `command -v conda` 的结果发回，不安装第二套Conda。

## 配置文件与自动步骤

1. environment-v100.yml：Conda环境规格，Python3.10、pip和构建工具。
2. requirements-v100.txt：已验证的Python包版本，含cu121的torch/vision。
3. setup_v100.py：校验上传包SHA256、保护性解包、新建或补齐指定环境、安装可编辑DETR、登记实际ACT路径、缓存路径、执行检查。
4. cloud_check.py：版本、CUDA前后向、模块路径、单示范检查、EGL/OSMesa渲染和一步交互，以及用户另外启动的真实单示范短训。

脚本先尝试EGL，再在独立进程尝试OSMesa。前者成功时可用GPU离屏渲染；后者是软件渲染备选。Python安装成功不等于驱动、网络和系统渲染库都已正确，因此会留下验收结果和错误日志。

默认不修改系统驱动、不升级CUDA、不改镜像原Python3.12/Torch2.5，也不运行apt。如果两种渲染都失败且日志显示缺少用户空间GL库，可显式补库重试：

```bash
python3 setup_v100.py --resume-existing --install-system-libs
```

该标志只安装libegl1/libgl1/libosmesa6/libglib2.0-0等Ubuntu用户空间库，要求root或可无交互sudo；不安装GPU驱动。网络或权限错误会停止，不循环修改机器。

只检查现有配置、不安装包：

```bash
python3 setup_v100.py --check-only
```

## 验收

终端显示 `ENVIRONMENT PASS. No training started.`。最新setup-logs目录含status.json、各阶段log、environment/result.json和成功渲染后端目录的render.png/result.json。检查真实显卡型号/显存、torch2.2.2+cu121、Python3.10、模块路径、pip check、HDF5(400,14)与(400,480,640,3)，CUDA前后向和渲染/一步交互通过。

运行失败先发对应日志末尾，不重建镜像、不删除数据。原始三个包以及配置文件保持不变，结果写入新目录。

## 验收后怎样开始第一段真实数据更新

先查看status.json中哪些步骤通过，再在云端执行：

```bash
source "$HOME/act_week1_v100/ACT-2/cloud_paths.sh"
conda activate act
cd "$ACT_PROJECT_ROOT"
(
  set -euo pipefail
  mkdir outputs/EXP-000-SINGLE
  python learning/cloud_v100_check.py \
    --project-root "$ACT_PROJECT_ROOT" \
    --mode smoke --updates 10 \
    --out outputs/EXP-000-SINGLE/run \
    2>&1 | tee outputs/EXP-000-SINGLE/train.log
)
```

该目录必须全新。若使用不同workspace/env-name，相应source和conda名称也要修改。

这是真实仿真episode_0的10次参数更新，图像保留原480×640，B=1、K=10、hidden128、encoder/decoder1，FP32；不需要V100上的BF16支持。统计量只取这个训练用episode，无验证集/成功率。它用于验证真实图像、动作、mask、前向、非零梯度、参数变化、日志次数和独立模型权重重载，不是正式ACT基线。

结果：loss.csv、smoke_checkpoint.pt、normalization_single_episode_debug.npz、result.json，updates自动按真实行数导出。无精确断点续训能力，不保存优化器状态，不覆盖Day1记录。

## 正式训练前仍要完成

原版官方入口不应直接拿单episode运行：80%划分会产生空训练集；constants.py的数据路径还是占位符；原版统计量会读全部episode。正式阶段需要目标50条合格示范、40/10固定episode划分、仅训练集统计量和审计、ISSUE-001修订记录，再冻结配置并启动正式训练。不能将单示范过拟合loss当成搬运成功率。

本配置包没有自动采50条、没有启动2000epochs、没有登录/续租/关机接口。2小时实例预付按用户单价估算2.50元，保留盘另计；结束前保存日志/权重并下载核验，在平台确认实例/磁盘计费状态。不要把Linux关机等同于停止所有计费。

来源：[PyTorch官方旧版本cu121配套](https://pytorch.org/get-started/previous-versions/)。云端实际环境、驱动、费用仍须用户运行结果/账单确认。
