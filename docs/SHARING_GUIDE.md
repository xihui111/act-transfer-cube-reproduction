# 仓库下载与本地克隆指南

本仓库公开提供 ACT 双臂方块转移复现的源码、配置、配对评估记录、演示视频与技术文档。无需运行训练或租用 GPU，即可直接在线审阅或下载全部文档与结果图表。

## 1 在线浏览与 ZIP 下载

1. 直接在仓库首页阅读 [README.md](../README.md)、[完整技术报告](PROJECT_HANDOFF.md) 与 [结果说明](RESULTS.md)。
2. 如需离线查看文档、图表或 [演示视频](../assets/demo.mp4)，可点击仓库主页右上角 `Code → Download ZIP` 下载完整仓库快照并解压。

## 2 使用 Git 克隆与同步

在本地新目录中克隆主分支并运行只读完整性校验：

```bash
git clone --branch main https://github.com/xihui111/act-transfer-cube-reproduction.git act-transfer-cube-review
cd act-transfer-cube-review
python -B scripts/check_release.py
```

`scripts/check_release.py` 仅使用 Python 3.10+ 标准库检查文件清单、SHA-256、Python 语法及本地文档链接，不加载深度学习依赖，也不会触发任何仿真或训练流程；通过时输出 `RELEASE_CHECK_PASSED`。

后续同步远端文档或代码更新时，可在仓库根目录执行：

```bash
git pull --ff-only
```

## 3 仓库外大文件说明

为保持代码仓库轻量可审阅，约 20 GB 的原始 HDF5 示范轨迹、模型权重 checkpoint 与完整评估录像未随 Git 仓库分发，其精确字节数与 SHA-256 清单保存在 [EXTERNAL_ASSETS.json](../artifacts/EXTERNAL_ASSETS.json)，重放与环境恢复要求见 [复现路线](REPRODUCE.md)。
