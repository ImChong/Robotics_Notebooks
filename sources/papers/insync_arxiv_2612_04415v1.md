# InSync: Aligning System 1 and System 2 in Agentic Robotics via Reinforcement Learning

- **作者：** Junwei Yu、Tsung-Han Wu、Zirui Wang、Fangzhou Zhao、Guanyou Li、Joseph E. Gonzalez、Adam Yala、David M. Chan、XuDong Wang、Trevor Darrell（UC Berkeley、UCSF、Duke University；前两位共同一作）。
- **版本：** arXiv:2612.04415v1，2026-12-01，CC BY 4.0。
- **原文：** [arXiv 摘要](https://arxiv.org/abs/2612.04415v1) · [PDF](https://arxiv.org/pdf/2612.04415v1) · [HTML](https://arxiv.org/html/2612.04415v1) · [用户提供的 alphaXiv 版本入口](https://www.alphaxiv.org/pdf/2612.insync)。
- **核对范围：** 21 页 arXiv PDF 正文 §1–5 与附录 A–D；交叉核对算法 1、式 (1)–(4)、表 1–4、图 3–6、附录表 B.1/C.1/C.2，以及项目页和固定源码。
- **通读：** 已完成

## 原文证据索引

- §2：System 2 结合目标、图像和前序记录出指令，固定 System 1 执行。以规则核查预期状态和实际执行结果；训练时使用仿真真值，推理不需要该验证器。
- 式 (2)–(4)：成功回合的奖励设下限；按该轮新增错误占比归因，而不是将同样的惩罚分给所有轮。算法 1 跳过组内最终奖励全相同的数据组。
- §3 与附录 B/C：EB-ALFRED 的已执行动作不一致占比与 RoboLab-120 / LIBERO-PRO 的被标记规划决策占比不是同一分母；学习效率是等效果训练计算量对照。
- 附录 A：规则只覆盖预设不一致类型，不解决物理安全；训练反馈依赖仿真真值，未验证用现实感知替代它来训练。
- 附录 D 是定性例子；作者项目页额外给出双臂 YAM 真机示例，不作为论文中的仿真结果或真机统计。

- [作者项目页归档](../sites/insync-robotics.md) · [作者源码归档](../repos/insync-robotics.md) · [知识详情](../../wiki/entities/paper-insync-2612-04415.md)
