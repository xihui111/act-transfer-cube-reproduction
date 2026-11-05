# 项目交接与复现文档

本目录是项目接手者的主要阅读入口。文档说明项目实际完成内容、参数与数据、结果依据、重要文件和后续复现所需条件。

| 阅读目的 | 文件 |
| --- | --- |
| 完整了解项目 | [PROJECT_HANDOFF.md](PROJECT_HANDOFF.md) |
| 下载可编辑交接说明 | [ACT项目完整交接说明.docx](ACT项目完整交接说明.docx) |
| 连续阅读排版版说明 | [ACT-project-handoff.pdf](ACT-project-handoff.pdf) |
| 找目录与关键源码 | [FILE_GUIDE.md](FILE_GUIDE.md) |
| 理解HDF5字段、划分和归一化 | [DATA.md](DATA.md) |
| 核对模型、训练和评估参数 | [PARAMETERS.md](PARAMETERS.md) |
| 理解成功率、配对与benchmark | [RESULTS.md](RESULTS.md) |
| 恢复环境与外部资产 | [REPRODUCE.md](REPRODUCE.md) |
| 查看已知故障和未验证项 | [KNOWN_ISSUES.md](KNOWN_ISSUES.md) |

建议先完整交接，再按“数据 → 参数 → 结果 → 复现”阅读；查代码时配合FILE_GUIDE。Word为可编辑版本，Markdown适合GitHub浏览，PDF适合连续阅读。

阅读与下载不需要租卡。完整历史重放需要仓库外数据、权重、审计文件及原路径合同，尚未验证任意新机器一键复现。文档中的历史命令是记录，不表示应直接再次执行已完成实验。

[私有分享与下载教程](SHARING_GUIDE.md)解释添加协作者、接受邀请、ZIP下载、Git克隆、更新和常见认证问题。个人账号私有仓库协作者为读写权限，不能单独设置只读。
