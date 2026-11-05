# 发布快照的完整性检查

本目录的[check_release.py](check_release.py)用于验证当前发布快照。它只依赖Python标准库，不导入ACT或Torch，不加载权重，不创建MuJoCo仿真。

在**仓库根目录**运行：

```bash
python -B scripts/check_release.py
```

脚本主要检查：

- 发布manifest中每个文件的大小和SHA，拒绝缺失或未登记文件。
- SHA256SUMS与manifest覆盖范围。
- 原版48个源码文件与复制来源指纹。
- Python语法可解析，但不执行项目Python。
- 作者编写文档的本地链接，以及不应随项目打包的资产类型。

通过时输出`RELEASE_CHECK_PASSED`并以退出码0结束；失败时输出具体不一致位置。

这个命令不会启动训练、评估或计时。通过只说明发布快照的静态完整性，不说明新机器GPU、渲染或完整重放已经通过。主动修改代码或文档后需审阅并更新发布清单，不能为了让检查变绿而直接忽略差异；复现前置条件见[REPRODUCE](../docs/REPRODUCE.md)。

[plot_readme_figures.py](plot_readme_figures.py)是另一项可选工具，需要Matplotlib。它读取已有训练和前向测量CSV，重绘首页两张图并记录输入SHA；不训练、不运行策略、不进行新计时。阅读和完整性检查不需要运行绘图工具。
