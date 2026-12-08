# Crossing the gap

- **类型：** 论文原文
- **arXiv 与版本：** <https://arxiv.org/abs/2008.06686v1>
- **PDF：** <https://arxiv.org/pdf/2008.06686v1>

- **通读：** 已完成
- **核对范围：** 通读 arXiv:2008.06686v1 正文 §§I–VI、表 I–III，并核对作者补充材料 §§1–6 的训练、动力学参数和评测口径。

## 原文核对

- RFI 保守策略真实 reaching、pushing、sliding 分别为 86%、81%、14%。滑动掉落率 57%，RFI+ 降至 14% 但成功率为 0%。结论取决于任务和指标，零样本策略训练仍使用真机轨迹来校准随机化范围。
- 作者将 reaching、pushing、sliding 分开测量，并比较在线动力学辨识、随机化和简单噪声策略。辨识从有限状态动作序列出发，可能出现多组参数对应近似行为。
- 对应条目：[Crossing the gap](../../wiki/entities/paper-as-116-crossing-the-gap-a-deep-dive-into-zero-shot-sim.md)
- 官方项目页核查：[as-116-crossing-the-gap-a-deep-dive-into-zero-shot-sim-project](../sites/as-116-crossing-the-gap-a-deep-dive-into-zero-shot-sim-project.md)。
- 源码运行入口：[eugval-sim2real-dynamics-simulation](../repos/eugval-sim2real-dynamics-simulation.md)。

- **作者补充材料：** <https://www.robot-learning.uk/_files/ugd/20f657_de06d432f5c64a3182e8c6ffb72af920.pdf>
