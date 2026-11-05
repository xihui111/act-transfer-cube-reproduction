# 项目演示与分析图

本目录用于快速展示项目结果：包含105秒演示和精选结果图。它们来自既有训练与评估，本次整理没有新增训练、回合或计时。

| 文件 | 看什么 |
| --- | --- |
| [project-workflow.png](project-workflow.png) | 静态的采集、训练、固定状态评估与交付流程，无需交互图渲染器 |
| [demo.mp4](demo.mp4) | 105秒、1280×720、25fps、无音轨的项目演示，含字幕和模式标签 |
| [success-rates.png](success-rates.png) | 同100状态下chunk与时间集成的成功率及95% Wilson区间 |
| [recovered-state-rewards.png](recovered-state-rewards.png) | 原3个失败初态在两种执行方式下的阶段奖励轨迹 |
| [state-021-comparison.png](state-021-comparison.png) | 状态021的两种执行方式关键帧对照 |
| [state-040-comparison.png](state-040-comparison.png) | 状态040的两种执行方式关键帧对照 |
| [state-061-comparison.png](state-061-comparison.png) | 状态061的两种执行方式关键帧对照 |
| [training-curve.png](training-curve.png) | 已有10000个训练记录和101个验证点，纵轴为对数尺度 |
| [forward-latency.png](forward-latency.png) | 已有100次前向测量的分布、median和P95，不是端到端控制延迟 |

建议先看视频，再看成功率和奖励曲线，需要定位现象时再看三张关键帧对照。

新增曲线只重绘已有CSV，数据指纹及处理规则在[evidence来源记录](../evidence/readme-figures-provenance.json)，生成入口为[plot_readme_figures.py](../scripts/plot_readme_figures.py)。

![同100状态的成功率与Wilson区间](success-rates.png)

![原3个失败状态的奖励对照](recovered-state-rewards.png)

97/100到100/100是本批状态上的描述性变化，配对McNemar `p=0.25`；所有时间集成回合首次到达奖励4后仍有回落。图像不能单独证明滑落、碰撞或夹爪力等物理根因，解释边界见[结果说明](../docs/RESULTS.md)。
