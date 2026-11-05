# ACT双臂方块转移项目交接说明

作者：陈纪坤。整理日期：2026年11月5日。项目类型：原版ACT的仿真复现、训练评测与实验工程。任务名称：sim_transfer_cube_scripted。

本说明面向项目接手者、面试官和协作者，集中说明做过什么、参数如何设置、数据如何处理、结果如何得到，以及文件应从哪里读起。结构化参数、原始记录和代码位于配套仓库；大数据及权重由独立归档保存。

## 1 项目概览与完成内容

项目在MuJoCo双臂Transfer Cube场景中，用示范监督训练ACT策略完成方块抓取与交接。目标是跑通环境、数据、云端训练、本地闭环评估、失败分析、推理开销测试和完整交付流程，并比较动作块执行与每步重预测加时间集成两种执行方式。

| 项目 | 已完成结果 |
| --- | --- |
| 环境 | WSL2 Ubuntu22.04，act环境，本地CUDA前后向/离屏渲染/模型加载检查；V100云端训练 |
| 正式示范 | 脚本专家生成50条合格轨迹，每条400步；另1条教学示范不混入正式集 |
| 数据划分 | 按完整episode分40训练/10验证，仅训练集拟合归一化统计 |
| 训练 | seed0、batch8、FP32、10000次参数更新，best在9900步 |
| 正式评估 | 同100固定初态，重建未训练对照0/100、训练后chunk97/100、时间集成100/100 |
| 配对分析 | chunk/时间集成配对97/0/3/0，差3个百分点，精确双侧McNemar p=0.25 |
| 推理测试 | 本地3060 Laptop6GB单次前向median20.959ms、p9526.258ms，固定输入微基准 |
| 交付 | 复现文档、逐步日志与结果图、105秒演示、2401文件完整归档及全量回读 |

已追溯的策略执行共303回合：300个正式回合加3个调试回合。旧交接的403是revision23文档同步时的计数错误，已追溯并在当前说明纠正；不据此推断存在额外100条评估，也不改写原始实验文件和已封存快照。

### 1.1 上游方法与本人工作

| 来源或工作 | 具体范围 |
| --- | --- |
| 上游ACT | 模型、Transformer/DETR组件、仿真任务、脚本专家及资源来自官方仓库 |
| 数据工程 | 环境检查、合格轨迹筛选、前400步奖励追踪、整轨迹划分、训练统计与数据版本记录 |
| 训练流程 | 云端环境配置、短训与正式训练组织、配置/日志/权重回传及验收 |
| 评估工程 | 独立适配器、固定初态协议、逐步动作记录、预处理审查和结果检查 |
| 执行方式分析 | 每步重预测及时间集成、聚合来源与权重追踪、同初态配对与失败状态对照 |
| 性能与交付 | 固定输入前向微基准、异常保存结果独立审计、文档/视频/文件清单与归档 |

项目没有提出新的ACT架构，没有完成VLA语言条件策略、强化学习训练、真机ACT部署或sim-to-real验证。求职方向中的VLA/后训练是后续目标，不改写本项目的实际范围。工程在官方代码与工具辅助下完成，成果描述不将全部上游代码归为本人从零开发。

## 2 任务输入输出与数据流

机械臂每步接收当前顶视图和关节/夹爪状态，策略预测目标动作，仿真执行后产生下一步观测与奖励，形成闭环轨迹。

```text
top RGB + qpos → 预处理 → ACT动作块 → 动作反标准化
→ 关节/夹爪位置目标 → MuJoCo执行 → 新观测与阶段奖励
```

| 接口 | 形状或含义 |
| --- | --- |
| 相机 | top单相机，RGB图像480×640×3，uint8 |
| 模型图像输入 | batch1时为(1,1,3,480,640)，维度依次B/K/C/H/W |
| qpos输入 | (1,14)，当前机械臂关节角与夹爪归一化开合量 |
| 单次预测 | (1,100,14)，未来100步目标动作 |
| action语义 | 绝对关节位置与夹爪目标，不是关节增量或力矩 |
| 控制周期 | DT=0.02秒；400步代表8秒仿真时间 |
| qvel | 数据中记录，当前策略不将其作为输入 |

14维顺序固定为左臂6关节、左夹爪、右臂6关节、右夹爪，索引分别0–5、6、7–12、13。关节角用rad；夹爪通道是归一化无量纲量，仿真接口再转换为成对手指的位置。不能把全部14维都标为弧度，也不能将预测动作再次加到qpos上。

## 3 数据采集与整理

### 3.1 示范生成与质量判定

使用脚本专家执行任务，再进行关节目标回放，正式保留50条合格示范，collection_seed=0。每条保存400步，用前400个动作执行后的最高奖励是否达到4判定资格，并保存末步奖励。上游回放额外执行的第401次转换单独记录，不用于将前400步失败的轨迹判成功。

正式文件位于原工作区outputs/outputs/transfer_cube_v1；collection.json、split.json和attempts.jsonl记录采集身份、筛选、划分与来源。当前正式collection有50条attempt记录，对应episode_0至episode_49。Day2教学示范单独留在data/day02_demo_raw。

### 3.2 HDF5数据字典

| 字段 | 形状 | 类型 | 内容 |
| --- | --- | --- | --- |
| observations/qpos | (400,14) | float32 | 动作前的关节/夹爪状态 |
| observations/qvel | (400,14) | float32 | 记录的速度，不作为本策略输入 |
| observations/images/top | (400,480,640,3) | uint8 | 顶视RGB；按单帧chunk，无压缩 |
| action | (400,14) | float32 | 对应绝对目标动作 |
| rewards | (400,) | float32 | 动作执行后的阶段奖励 |
| initial_cube_pose | (7,) | float64 | 初始xyz及wxyz四元数 |

属性包括sim、source_commit、attempt_id、collection_seed、max_reward_400、last_reward_400、extra_replay_reward_401。训练主要使用图像、qpos和action；奖励与初态支持质量及评估审计。完整字段以docs/DATA.md和结构化配置为准。

### 3.3 划分与归一化

按完整轨迹划分40条训练、10条验证，split_seed=0，对应16000训练帧和4000验证帧。相邻帧不随机拆进两边；验证轨迹不参与统计。完整编号保存在configs/data/split.json。

qpos和action分别计算14维mean/std。std使用ddof=1，下限裁到0.01，保存float32；显示为0.009999999776来自浮点表示。dataset_stats.pkl还含example_qpos(400,14)，它是示例轨迹，不是新的归一化向量。仓库提供可直接阅读的normalization.json，原PKL随大资产归档。

```text
图像：HWC → B,K,C,H,W → 除255
ImageNet标准化：仅在ACTPolicy内部执行一次
qpos_norm = (qpos - qpos_mean) / qpos_std
action = prediction * action_std + action_mean
```

推理沿用训练统计，没有重复ImageNet标准化、额外qpos相加或临时clip。归一化文件必须与checkpoint配套。

## 4 模型与环境参数

原版来源为https://github.com/tonyzhaozh/act，commit742c753c0d4a5d87076c8f69e5628c79a8cc5488，48个源文件/资源锁定。发布副本保持原相对路径及字节，保留ACT MIT与DETR Apache2.0许可证。

| 模型项 | 实际值 |
| --- | --- |
| backbone | ResNet18，ImageNet预训练 |
| camera_names | top |
| num_queries | 100 |
| hidden_dim | 512 |
| dim_feedforward | 3200 |
| encoder层数 | 4 |
| 配置decoder层数 | 7 |
| 注意力头数 | 8 |
| latent_dim | 32 |
| KL权重 | 10 |
| dropout | 0.1 |
| 位置编码与激活 | sine / ReLU |
| pre_norm | False |
| 推理潜变量 | z=0 |

重要实现细节：原Transformer返回各解码层中间输出的stack，DETRVAE取其中[0]作为动作头输入。配置dec_layers=7不应被解释为动作头采用最后第7层输出。本项目保留原实现，不在冻结代码上静默修正。

| 环境项 | 实际记录 |
| --- | --- |
| 本地系统 | Windows＋WSL2 Ubuntu22.04，Conda环境act |
| Python | 3.10.22 |
| torch / torchvision | 2.2.2+cu121 / 0.17.2+cu121 |
| NumPy / h5py | 1.26.4 / 3.10.0 |
| MuJoCo / dm_control | 2.3.7 / 1.0.14 |
| OpenCV / matplotlib | 4.8.1 / 3.8.4 |
| 本地GPU | RTX3060 Laptop，6GB |
| 云端训练GPU | 智星云V100-SXM2-32GB |
| 本地渲染 | OSMesa离屏渲染 |

## 5 训练流程与参数

先检查数据和环境、完成短训，再进行正式10000次更新。一次更新对应一次optimizer.step，不是一个epoch。依据验证loss选择best，不依据正式测试成功率挑模型。

| 训练项 | 实际值 |
| --- | --- |
| seed / batch / precision | 0 / 8 / FP32 |
| 参数更新次数 | 10000 |
| optimizer | AdamW |
| lr / lr_backbone | 1e-5 / 1e-5 |
| weight_decay | 1e-4 |
| validation_every | 每100更新；含step0，共101点 |
| 验证采样 | 每验证episode固定可复现起点，NumPy seed10000 |
| DataLoader | num_workers=0，pin_memory=True，train shuffle |
| 最长运行上限 | 配置max_minutes=90，不是实际学习时长 |
| best step / validation loss | 9900 / 0.08254009187221527 |
| 末步validation loss | 0.08632562905550004 |
| LR调度 / 梯度裁剪 | 当前runner均未使用 |
| 精确断点续训 | 不支持；保留optimizer文件不等于支持恢复完整训练状态 |

训练样本从轨迹随机起点取后续动作，padding到400；ACTPolicy再截取num_queries=100。损失为L1重建项＋10×KL。原L1实现先逐元素求误差、乘非padding掩码，再对完整张量mean，没有按有效元素数重新归一化。val_loss不是弧度误差，也不是任务成功率。

训练run保留config_resolved.json、normalization_provenance.json、dataset_stats.pkl、loss.csv、validation.csv、policy_best.ckpt、policy_last.ckpt、optimizer_state.pt和manifest。原始目录中的嵌套outputs来自历史回传布局，未移动以保留路径合同。

## 6 评估协议与执行方式

### 6.1 固定初态与成功定义

每条件100回合、每回合400步；训练seed和policy_seed均为0。初态用numpy.default_rng/PCG64、seed60000生成，排除50正式示范及3调试初态。只随机x∈[0,0.2]和y∈[0.4,0.6]，z=0.05与四元数[1,0,0,0]固定，不代表六自由度位姿泛化。

| 奖励 | 仿真器阶段条件 |
| --- | --- |
| 0 | 未满足阶段接触条件 |
| 1 | 右侧指定夹指接触方块 |
| 2 | 右侧指定夹指接触且方块不触桌 |
| 3 | 左侧指定夹指接触方块 |
| 4 | 左侧指定夹指接触且方块不触桌 |

主成功判据为动作1–400执行后的最高奖励达到4，同时保留final_reward。奖励是即时接触条件，可以跳级或回落，不是只增不减的累计进度。return为辅助奖励总和，不替代成功率。

### 6.2 三种条件

未训练对照使用seed0重建、0次任务训练的模型，保留ImageNet骨干并共用训练集统计；不是全网纯随机，也不是历史训练起点权重原件。

chunk模式每100步查询一次，每次输出100步动作，400步共4次模型调用。训练后基线直接复用既有Day5结果，没有为了比较重复执行。

每步重预测加时间集成每步查询，400步共400次调用。在当前t收集查询s预测的第t−s个动作，有效s为max(0,t−99)至t。按旧到新rank使用exp(−0.01×rank)，归一化后加权；旧候选权重较大，保留原版约定。最近100个动作块每回合重置；合法零预测不当作空位。用float64聚合后转float32。

## 7 正式结果与失败分析

| 条件 | 成功数 | 95% Wilson区间 | 末步奖励4 | 每回合调用 |
| --- | --- | --- | --- | --- |
| 重建未训练chunk对照 | 0/100 | 0%–3.70% | 0 | 4 |
| trained chunk | 97/100 | 91.55%–98.97% | 97 | 4 |
| trained每步重预测＋时间集成 | 100/100 | 96.30%–100% | 100 | 400 |

![同100状态两种执行方式的成功率](../assets/success-rates.png)

chunk与时间集成配对：两者均成功97，仅chunk成功0，仅时间集成成功3，两者均失败0。成功率差为3个百分点，精确双侧McNemar p=0.25。当前可陈述观察到改善，不称统计显著，也不能由不显著推断两种模式相同；边际Wilson区间不是配对差区间。

| 原失败状态 | chunk最高/末步 | 时间集成最高/末步 | 首次奖励4动作步 | 首次4后低于4步数 |
| --- | --- | --- | --- | --- |
| 021 | 2 / 0 | 4 / 4 | 288 | 10 |
| 040 | 2 / 0 | 4 / 4 | 218 | 44 |
| 061 | 2 / 0 | 4 / 4 | 292 | 6 |

![原三例失败状态奖励对照](../assets/recovered-state-rewards.png)

时间集成100个成功回合全部存在首次4后的奖励回落，不能称全程稳定。顶视图有遮挡，奖励和关键帧能说明满足接触判据的变化，不足以确定滑落、碰撞或夹爪力等物理根因。两种方式同时改变查询频率与聚合，尚未分离各自贡献。

### 7.1 收尾异常的处理

Day6的100条轨迹均已保存后，冻结执行器在收尾读取审计文件时将str传给Path-only接口，原summary保留failed_or_interrupted。独立离线审计核对100轨迹/40000步、40000次聚合重建、100视频40000帧与100末帧PNG后接受保存结果。原summary、manifest和执行器没有被改写；代码中的已知故障与退出清理告警继续记录。

## 8 独立推理开销与解释范围

测试同一ACT模型共同的单次前向代价。设置为3060 Laptop6GB、FP32、batch1、关闭TF32、eval/inference_mode、z=0。固定输入来自已保存chunk000的有损视频首帧与对应qpos。20次预热加100次测量，共120次前向；本次整理没有重新运行计时。

| 指标 | 数值 |
| --- | --- |
| median | 20.959272 ms |
| p95 | 26.25771815 ms |
| mean | 21.5648157 ms |
| min / max | 16.643430 / 29.581193 ms |
| 超过20ms的样本 | 72/100，仅本微基准计数 |
| 400步chunk前向预算4L | 83.837088 ms，估算 |
| 400步时间集成预算400L | 8383.7088 ms，估算 |

每次前后CUDA同步，计入ACTPolicy调用、内部标准化、Python调度和等待GPU完成。不计模型加载、视频解码、外部预处理、输入输出传输、CPU聚合、仿真、渲染或写文件。p95不是95%置信区间，4L/400L不是实测回合耗时，也不能据调用数100倍写成实际耗时100倍。当前不支持端到端50Hz实时控制结论。

## 9 关键资产与来源指纹

| 对象 | SHA256 |
| --- | --- |
| best checkpoint | 37b92778dc3b607b8327c4c416b484d1ca3b800781c5d1cd151abc81d6fe8e6c |
| config_resolved.json | 55de5de497db2651119c5e8a2dca2678c90ca39736b0b2dfb5780e9e8fe5cbb0 |
| dataset_stats.pkl | 5049227bc5e41888ce0e335d2e9493be4051da2630c8a2ac618f0766cc22fa4c |
| 数据版本collection | 3388530f5fbd13e94e330308b7c5ce93ec4a42fe2646efcf6b7427cff0e051bb |
| 100初态清单 | ef2c9bdd1e1c3fb4760341fa8791b6b759d2ca3c6e3fc39c0c8378f5273de53a |

源码SHA、训练配置、划分、协议、原始轨迹与审计形成证据链。仓库整理只复制选定文件并生成新说明，不修改原资产或原执行代码。清单中的来源与复制件SHA可由scripts/check_release.py核对；完整历史大资产清单在artifacts/EXTERNAL_ASSETS.json。

## 10 原始工作区目录与重要性

原项目根为/home/xihui/ACT-2。Windows可通过\\wsl.localhost\Ubuntu-22.04\home\xihui\ACT-2访问。原路径保留，避免破坏冻结合同。

| 原位置 | 保存内容 | 重要性与处理 |
| --- | --- | --- |
| act/ | 官方48文件、模型/仿真/专家/资源/许可证 | 核心；保持字节与相对路径 |
| learning/ | 自编采集、训练、评估、统计、检查入口 | 核心运行文件原位保留；教学辅助另作副本分组 |
| outputs/outputs/transfer_cube_v1/ | 50条正式主HDF5，约18.44GB | 核心大资产，不进普通Git |
| outputs/outputs/outputs/DATA-002/ | collection/split/attempts及辅助采集副本 | 保留主清单；重复/截断副本不是正式数据 |
| outputs/outputs/outputs/EXP-001/ | best/last/optimizer、统计、配置与训练日志 | 核心；权重外置，小型参数/CSV入整理目录 |
| outputs/EVAL-STATES-D5-TEST-v1/ | 100固定初态及元信息 | 核心协议资产 |
| outputs/EVAL-D5-*与EVAL-D6-* | 正式轨迹、CSV、视频、末帧和配置 | 原始评估证据，不移动或重写 |
| outputs/ANALYSIS-*与BENCH-* | 审计、配对统计、图表和前向样本 | 核心证据；精选摘要/CSV/图入仓库 |
| deliverables/ | 旧轻量包、报告视频、职业材料索引 | 保留封存版本；简历和个人资料不进入项目仓库 |
| docs/ | 每日带学、状态、交接与历史跟进 | 原始学习记录；新仓库只放精选重写说明 |
| data/day02_demo_raw/ | 教学单示范 | 辅助学习材料，不混正式50条 |

原outputs约38.32GB，其中包含大量辅助重复副本；正式完整归档约20.97GB。大小差异不意味着缺少正式主数据。两份辅助HDF5曾截断，主episode_2与episode_37通过验收；不应把截断副本复制成新的正式数据。原123.py、教学产物、云端准备和备份不属于主流程入口。

## 11 整理后的仓库目录

新目录位于Windows工作区projects/act-transfer-cube-reproduction，原实验工作区不改。仓库按“入口文档、核心代码、参数、证据、媒体、外部资产、辅助历史”分组。

```text
act-transfer-cube-reproduction/
  README.md                     项目首页与最短阅读路线
  act/                          官方48文件与原许可证
  learning/                     12运行Python＋6检查Python＋必要合同
  configs/                      模型/训练/数据划分/归一化/评估协议
  evidence/                     关键结果、CSV与来源指纹
  assets/                       精选图、末帧与105秒演示
  docs/                         完整交接说明、数据字典、复现与目录指南
  artifacts/EXTERNAL_ASSETS.json 仓库外大文件的大小/SHA/恢复路径
  scripts/check_release.py      纯静态发布包检查
  archive/                      教学辅助副本与历史索引
  .gitignore                    排除数据、权重、环境与私人材料
  .gitattributes                保持冻结源码字节与行尾
  RELEASE_MANIFEST.json          整理后文件清单与SHA
```

learning/week1_accelerated/source-contract.json必须与训练入口同目录，不能只复制.py。6个检查文件保留在learning原位，因为同层导入及路径约定不能随意改成tests。次要参考副本放archive；它们因位置改变可能不再适合直接执行，主流程只使用原位核心入口。

### 11.1 关键文件的阅读顺序

| 顺序 | 文件 | 需要理解什么 |
| --- | --- | --- |
| 1 | README.md与docs/PROJECT_HANDOFF.md | 范围、结果、接手路线 |
| 2 | configs/model.json与configs/data/normalization.json | 模型参数和尺度语义 |
| 3 | learning/week1_accelerated/act_week1.py | 合格数据、训练、验证、输出合同 |
| 4 | act/policy.py和act/detr/models/detr_vae.py | 原模型训练/推理及实现细节 |
| 5 | day05_evaluate_formal.py与day05_formal_common.py | 固定100状态和对照协议 |
| 6 | day06_temporal_aggregation.py与day06_evaluate_temporal.py | 候选动作对齐、权重与记录 |
| 7 | day06_compare_results.py与evidence/ | 配对、失败变化和证据追踪 |
| 8 | day06_benchmark_forward.py | 固定输入与计时边界 |

## 12 接手与复现路线

### 12.1 只了解项目

先读首页和本说明，再看assets/demo.mp4、成功率与失败状态图。evidence/summary.json和CSV提供可直接读取的指标；不需要先租卡或下载权重。

### 12.2 校验整理目录

从整理后的项目根运行以下纯标准库命令，只核文件/SHA/Python语法/本地链接，不导入Torch、不创建仿真或回合：

```bash
python -B scripts/check_release.py
```

### 12.3 恢复历史结果

完整大资产由作者私下提供。已接受归档为D:/ACT-archives/ACT-transfer-cube-full-v1，2401payload、20,969,257,951字节，含50主HDF5、3份权重和1份优化器状态；复制及目标全量回读已通过，原件未删移。

恢复时按artifacts/EXTERNAL_ASSETS.json和原归档workspace/cache映射放回原根目录及缓存位置。既有正式协议含绝对路径、文件SHA、环境、基线审计引用；换project-root不会自动迁移协议。原97/100与100/100重放应恢复完整原资产和固定路径，或者另建迁移合同。新clone只承诺代码阅读和静态检查；干净机器完整环境/模型重放尚未验证。

### 12.4 开展新的训练或评估

采集和训练入口支持project-root参数；新实验应使用新DATA/EXP目录、重新记录环境和数据合同，先短训再正式训练。不要覆盖原run或为兼容新机器修改冻结代码却沿用旧协议。collect的resume是续录，不等于训练精确续训。

本交接整理没有启动新的训练、评估或计时。运行命令记录与已知限制见docs/REPRODUCE.md及archive/RECORDED_COMMANDS.md；其中历史执行命令仅供查阅，不意味着应重复执行已有run。

## 13 结果局限与遗留事项

- 单任务、一个训练seed、固定100初态，且只随机平面xy；不能扩大成跨任务、跨机器人或六自由度泛化。
- 97到100为描述性改善，重预测和聚合尚未隔离；存在成功后的奖励回落。
- 独立前向微基准不是完整控制链路实时性或实际回合耗时。
- Day6收尾类型错误和退出清理警告保留，保存轨迹经独立审计接受。
- 旧EXP-000短训及DAY03-PIPELINE原件缺回传，旧/新数据版本关系不能凭相同划分认定完全等价。
- 两个辅助截断副本与重复文件不进正式主数据；不在本次整理中删除原文件。
- 403旧总计已追溯为文档错误，当前按300正式＋3调试统计。
- 没有验证新机器完整恢复和精确断点续训；账单与实际学习小时未核算，不能把账本0解释为实际免费。

## 14 接收者验收清单

接收者应能从文件确认项目来源与本人工作，读懂14维状态/动作及归一化，找到50条数据的划分与版本，识别训练参数和best选择依据，解释三条件各n=100的成功率与配对结论，区分微基准与端到端耗时，并知道大文件从哪里恢复。

交接时同时提供本说明、私有GitHub仓库访问权限，以及需要重放时的大资产私下传输方式。代码仓库和普通Git不是20GB数据备份的替代品。访问者需要作者另行授予私有仓库权限；本轮不自动邀请任何未指定人员。

来源入口：https://github.com/tonyzhaozh/act。仓库目标：https://github.com/xihui111/act-transfer-cube-reproduction。具体发布状态以仓库README及发布验收记录为准。
