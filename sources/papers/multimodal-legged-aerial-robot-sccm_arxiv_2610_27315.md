# Legged-Aerial SCCM（arXiv:2610.27315）

> 来源归档（paper）

- **核对范围：** 通读 [arXiv:2610.27315v1](https://arxiv.org/pdf/2610.27315v1) 的 §I–VII、式 (1)–(19)、表 I 与图 1–9。核对两套离线度量、带松弛变量的在线 CLF-QP、MATLAB 仿真与启发式实机对照。
- **通读：** 已完成
- **标题：** Design and Control of a Multimodal Legged-Aerial Robot Through Separate Control Contraction Metrics
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2610.27315>
- **PDF：** <https://arxiv.org/pdf/2610.27315>
- **作者：** Kaushik Venkatesh Krishnamurthy, Eric Sihite, Alireza Ramezani, Morteza Gharib
- **arXiv 评论栏：** Presented at 2026 IEEE International Conference on Intelligent Robots and Systems, Pittsburgh PA

- **入库日期：** 2026-10-26
- **一句话说明：** 基于分离控制收缩度量的多模态四足空地机器人设计与控制。

## 开源状态

- arXiv 摘要页与评论未见代码或项目页链接（仅核对 arXiv 摘要页，不代表未发布）（2026-10-26，仅核对 arXiv 摘要页）

## 核心摘录

1. **策展来源：** [【10.19-10.23前沿论文动态】人形／四足39篇](../blogs/wechat_senlanke_weekly_humanoid_quadruped_2026-10-19_23.md)
2. **周报所述问题：** 步行和飞行具有不同动力学及控制需求，直接使用统一模型难以兼顾两种模式和推力辅助小跑。
3. **周报所述创新点：** 分别离线求解步行与飞行的控制收缩度量，再通过在线能量型 CLF-QP 统一分配控制；同时研制带四个推进器的四足空地平台并验证推力辅助小跑。
4. **arXiv 摘要（英文节选）：** The integration of dynamic legged locomotion and aerial mobility offers versatility that is deterred by challenges in payload distribution, actuation, and the contrasting requirements of both domains. In this paper, we present the design and operation of a multimodal quadrupedal aerial-legged robot. The presence of legged aerial systems also allows for thruster-assisted legged locomotion, which we make possible with a unified control framework using Control Contraction Metrics (CCM).

**对 wiki 的映射**

- [paper-multimodal-legged-aerial-robot-sccm](../../wiki/entities/paper-multimodal-legged-aerial-robot-sccm.md)
