# 仓库外大文件索引

本目录保存大资产的查找与校验信息，**不保存大资产本体**。主要入口为[EXTERNAL_ASSETS.json](EXTERNAL_ASSETS.json)。

该文件保留历史恢复清单的1442条索引，其中既有大文件，也有恢复所需的小文件。完整归档总计2401个payload文件、20,969,257,951字节，原位置为`D:/ACT-archives/ACT-transfer-cube-full-v1`。

| 索引字段 | 如何理解 |
| --- | --- |
| `group` | 文件所属资产类别 |
| `bytes` / `sha256` | 比对文件大小与内容身份 |
| `original_relative_path` | 相对原ACT工作区的位置 |
| `original_absolute_cache_path` | 特殊缓存的原绝对位置，如ResNet18权重 |
| `archive_relative_path` | 特殊缓存对应的归档内位置 |
| `included_as` | 已精选打包进本仓库的位置；null表示未包含，不等于文件丢失 |

需要完整恢复时，向项目作者申请私下传输大资产，再结合完整归档的原manifest和COPY_COMPLETE记录校验、恢复；本仓库没有托管20GB下载地址。

建议先读[复现路线](../docs/REPRODUCE.md)，再查本索引。私有仓库访问权限与大文件传输是两件事；获得GitHub访问或下载ZIP，并不会自动取得checkpoint、HDF5和完整评估轨迹。
