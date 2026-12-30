# HERON-E0: Scaling Unified Skill Learning for Humanoid Loco-Manipulation

- **类型：** paper
- **机构：** 松延动力（Noetix Robotics）Scalabot（缩放机器人）
- **作者：** Puyue Wang、Zhiliang Zhu（共同一作）、Zijie Yang、Zihao Zhang、Yixuan Liu 等19位作者；Zheyuan Jiang、Baorui Ma、Chen Yu 为通讯作者。
- **原文：** [arXiv:2612.44790v1](https://arxiv.org/abs/2612.44790v1) · [PDF](https://arxiv.org/pdf/2612.44790v1) · [HTML](https://arxiv.org/html/2612.44790v1)
- **项目：** https://scalabot.noetixrobotics.com/blog/heron-e0
- **代码：** https://github.com/Noetix-Robotics/HERON-E0
- **核对范围：** 2026-12-30，v1 39 页；正文第1–29页（§1–8、式1–13、表1–14、图注和作者表），参考文献页30–39为书目，未逐篇追读引用；无额外附录。结合官方中文博客完整正文和 GitHub README/树核查。
- **通读：** 已完成

## 核心摘录

1. §2：E0-Ground 从1–7张有序 RGB 与动作查询预测参考相机系的三维米制交互点和交互方向。AFFORA-4M 为4,007,305例，三类子集1,293,945、1,006,729、1,706,631相加一致。AFFORA-Bench 为独立401场景4,000例；E0-Select 用前缀正确奖励、候选顺序交换一致性和 GRPO 训练。映射：[核心原理](../../wiki/entities/paper-heron-e0.md#核心原理)。
2. §3–4：统一骨架36标量（3+4+29），部分记录只约束可观测端点或根路径，未观测身体由运动补全估计；质检后固定编码器形成32×64 latent 训练目标，条件流匹配训练动作专家，微调适配具体平台。映射：[训练](../../wiki/entities/paper-heron-e0.md#核心原理)。
3. §5.2.4表9–11：N3为30Hz动作采样、最小stride8、50Hz底层跟踪、1kHz关节目标；G1输入 RGB 256²、本体43D、输出32×(64+14)，50Hz步进、stride26、6步前缀、500Hz电机更新。G1五项每项10回合，36/50→45/50，半示范36/50；各任务独立微调，不是单策略五项零样本。映射：[工程实践](../../wiki/entities/paper-heron-e0.md#工程实践)。
4. §5.3/5.4：空间目标三操作均值86.7→100%，独立拾取试验5/10→8/10；E0-Ground 8B 的 Acc@5/10/50cm 分别15.60/39.95/98.28%，15.60%提示精细交互定位仍有显著误差。E0-Select 四选一75.2%，非物理长程成功率。映射：[实验与评测](../../wiki/entities/paper-heron-e0.md#实验与评测)。

许可证：arXiv HTML 记录永久非独占发布许可；不视为数据或源码再分发授权。
