# 模型训练与评估参数

本文件记录已完成实验的实际参数。结构化配置位于[model.json](../configs/model.json)及configs下的原始训练和评估记录；本文不发起新实验。

## 输入输出

| 项 | 值 |
| --- | --- |
| task | sim_transfer_cube_scripted |
| 相机 | top，RGB 480×640×3 |
| 图像张量 | (B,K,C,H,W)，本评估(1,1,3,480,640) |
| qpos | (B,14) |
| 动作块 | (B,100,14) |
| 动作 | 绝对关节/夹爪目标，非delta |
| DT / episode | 0.02秒 / 400步，8秒仿真时间 |

## ACT

| 参数 | 值 |
| --- | --- |
| backbone / camera | ImageNet ResNet18 / top |
| num_queries | 100 |
| hidden_dim / dim_feedforward | 512 / 3200 |
| enc_layers / configured dec_layers | 4 / 7 |
| nheads / latent_dim | 8 / 32 |
| kl_weight / dropout | 10 / 0.1 |
| position_embedding / activation | sine / ReLU |
| pre_norm / 推理潜变量 | False / z=0 |

原Transformer返回解码层中间输出stack，DETRVAE选择`[0]`送入动作头；不能将配置dec_layers=7解读为动作头取最后第7层。本项目保留上游实现。

## 正式训练

| 参数 | 值 |
| --- | --- |
| 数据 / split seed | 50条，40训练/10验证 / 0 |
| seed / batch / precision | 0 / 8 / FP32 |
| optimizer / weight_decay | AdamW / 1e-4 |
| lr / lr_backbone | 1e-5 / 1e-5 |
| 更新次数 | 10000次optimizer.step |
| 验证频率 | step0及每100步，共101点 |
| 验证起点采样seed | 10000 |
| DataLoader | workers0，pin_memory=True，训练shuffle |
| 梯度裁剪 / LR scheduler | runner未使用 |
| max_minutes | 90分钟上限，非实际学习时长 |
| best step / val_loss | 9900 / 0.08254009187221527 |
| 最终val_loss | 0.08632562905550004 |

L1逐元素误差先乘非padding掩码，再对完整张量取mean；未按有效元素数量重新归一化。总loss为该L1与10×KL之和。它不是物理单位的关节误差或任务成功率。保存optimizer文件并不代表支持精确断点续训；collect的resume仅是续录。

## 正式评估与聚合

| 项 | 值 |
| --- | --- |
| 条件数与样本量 | 未训练chunk、训练后chunk、训练后时间集成，各100 |
| states seed / generator | 60000 / numpy.default_rng PCG64 |
| 随机初态 | x∈[0,0.2]，y∈[0.4,0.6]；z=0.05，wxyz=[1,0,0,0]固定 |
| policy seed / episode horizon | 0 / 400步 |
| 主成功判据 | 动作1–400后最高reward=4 |
| chunk查询次数 | 每100步查询一次，共4次 |
| temporal查询次数 | 每步一次，共400次 |
| temporal候选 | 最近100次预测中对齐当前t的动作 |
| temporal权重 | 按旧到新rank，exp(-0.01×rank)，归一化；旧候选较重 |
| 聚合精度 | float64加权，结果转float32，每回合清空buffer |

未训练对照是seed0重建模型，保留ImageNet骨干和训练集统计、0次任务训练；不是全网纯随机，也不是历史训练起点原件。合法零动作不能用作空候选标志。

## 环境与基准

Python3.10.22，torch2.2.2+cu121，torchvision0.17.2+cu121，NumPy1.26.4，h5py3.10.0，MuJoCo2.3.7，dm_control1.0.14，OpenCV4.8.1，matplotlib3.8.4。云端智星云V100-SXM2-32GB；本地WSL2 Ubuntu22.04、RTX3060 Laptop6GB、OSMesa。

前向基准固定单个保存输入，batch1/FP32、关闭TF32、eval/inference_mode、z=0，20次warmup加100次测量，前后CUDA同步。详细计时边界见[结果说明](RESULTS.md)。
