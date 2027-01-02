# Robota-PD: Compressing Reasoning and Accelerating Training in Robot-Use Agents via Privileged Distillation

- **类型：** 论文 / 技术报告
- **原文：** [arXiv:2612.46308v1](https://arxiv.org/abs/2612.46308v1)，2026-12-29；[HTML](https://arxiv.org/html/2612.46308v1) / [PDF](https://arxiv.org/pdf/2612.46308v1)
- **作者：** Peiran Wu、Yunze Liu、Jing Wang、Haonan Ge、Yuchao Gu、Jin Cao、Yunong Liu、Zhuoyang Zhang、Wenkun He、Yecheng Wu、Dantong Niu、Zhen Dong、Yuke Zhu、Linxi Fan、Song Han、Han Cai
- **机构：** 英伟达（NVIDIA）
- **项目：** [项目页归档](../sites/robota-pd.md) / [共享仓库核查](../repos/robota-pd.md)
- **核对范围：** 2026-12-31，通读 arXiv HTML §1–6（公式 1–8、图 1–7、表 1–4），附录 A（表 5–6、异步训练与 privileged harness 实现）、浏览 49 条参考文献目录，项目页及官方固定仓库。未运行 27B 推理、仿真 RL 或真机。
- **通读：** 已完成

## 关键机制与证据

- §2.1：同初态 8 学生/8 冻结特权教师 rollout，教师不进 loss 与组均值、方差。动态过滤零方差；学生自身 token-mean REINFORCE 采用 GRPO 组标准化优势、DAPO 动态采样。成功教师/失败学生增加轨迹奖励（对象位移、路径 DTW、接近与拒绝率）；成功学生/全教师完整失败才在优势层 Boost，β=0.35、floor=0.25。两者同成功不加轨迹项；两者同失败不凭空添加信号。README 简化表对此含糊，以正文公式 (5)/(8) 和官网实验结构为准。
- §2.2：Fast 同起 PEAR LIBERO-only step225，低 effort 学生 vs xhigh 教师。思考 token 阈值 256/1024/3072；长度 penalty 0.20，成功 bonus 0.08；轨迹系数 0.30，使成功回报始终高于失败。40 steps ~0.2k 等效 H100 GPU-h，不代表从零训练成本。
- §2.3：Lite 用 Qwen3.8-27B，双标定 RGB、state、指令与交互历史；locate 多视角射线最小二乘三角化或单视图与高度平面相交，measure 轮廓平面最小面积旋转框，look 重投影，reach 检查 IK，note/finish。teacher 仅训练时利用仿真投影真值，若结果误差≤2 mm 接收，否则提高小数精度，最多三位；仍失败保留教师输入结果。学生训练/部署均不读取 GT；仅奖励使用，0.30 perception+0.30 trajectory 的上界不超过任务回报。
- §3–4：Fast LIBERO 2000 episodes，13.3→46.3%，0.92k→0.37k token/turn；RoboDojo 328 episodes 17.7→29.3%，1.12k→0.42k token/turn。Lite 三套 1500 episodes 72.7%/4.7k 等效 H100 GPU-h（教师及学生总），PEAR 同数据 73.6%/13k+；同 compute 复现 33.9%，但接口不同。
- 四套 2000 episodes Lite 71.3%/6k+ 对 PEAR 74.4%/20k+，Long 48.0 vs 53.2%。LIBERO-Plus 61.3 vs 62.2%，噪声 46.0 vs 60.0%、初始位姿 61.7 vs 37.9%；LIBERO-Pro 61.7 vs 62.1%。BOP YCB-Video 500 标定真实图像对 Parsed-Only 3D MAE 2.85 vs 3.30 cm，不能当真机操作成功率。
- 附录 A：Fast 64×H100，16 trainer/48 rollout；Lite 阶段 1 教师 32 H200、学生 16 GB200，阶段 2 16 GB200。异步隔离 rollout 与 train，版本最大滞后 4、NCCL 同步、top-32 log-prob score centering、3 draft tokens MTP；无 KL/entropy penalty/importance clipping。数值为作者报告。

## 对 wiki 的映射

- [Robota-PD 独立论文实体](../../wiki/entities/paper-robota-pd.md)


## 2027-01-02 增量复核

- [原文元数据](https://arxiv.org/abs/2612.46308) 仍为 2026-12-29 v1、19页；本次复核 PDF 表1–4、官网结果表与署名，不重复创建论文实体。
- 官网精确 token 数 923→367（39.76% 留存，减少60.24%，2.515×），1120→420（减少62.5%，2.667×）。成功率是 +33.0 与 +11.6 个百分点，不是相对百分比。
- 独立重算6项平均值：四套 Lite 71.25%/PEAR74.35%，三套 Lite72.7333%/同算力复现33.8667%，四项文本89.0%/五项多模态76.98%；按展示精度为原表相应值。均为公开表格算术而非模型结果。
- BOP parsed-only 3D MAE 3.30→2.85 cm，下降13.64%；较 PEAR 的平均文本/多模态提高1.7/0.2pp，较 base 的多模态下降0.2pp；各任务不保证提升。四套训练6k+对20k+为近似预算且成功率相差3.1pp；教师开销已计。
