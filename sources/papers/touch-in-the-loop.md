# Touch in the Loop: Hierarchical Visuo-Tactile World Action Models for Contact-Rich Manipulation

- **类型：** paper
- **机构：** 北京航空航天大学、新加坡国立大学、它石智航、复旦大学、中国科学院自动化研究所
- **原文：** [arXiv 2612.13532v1](https://arxiv.org/abs/2612.13532v1) · [HTML](https://arxiv.org/html/2612.13532v1) · [PDF](https://arxiv.org/pdf/2612.13532v1)
- **项目页：** https://bl9cksheep.github.io/touch-in-the-loop/
- **代码：** https://github.com/bl9cksheep/touch-in-the-loop-code
- **核对范围：** 2612.13532v1，25 页；方法、实验、局限与随文附录，重点见下列对应页。
- **通读：** 已完成

## 核心摘录

1. §3–4 与附录 A–B：TouchAtlas 有 32,081 条轨迹、105 项任务、26 种接触行为。TouchCompass 区分活触觉对当前动作的修正、交互状态对下一块预测的修正。验证时应同步记录触觉采样、动作下发与更新预测的时间戳。 对 wiki 的映射：[详情](../../wiki/entities/paper-touch-in-the-loop.md#核心原理)。
2. 表 2 八项真机任务等权平均归一化任务分 73.75，经 TouchAtlas 预训练为 79.75，不是两种成功率。项目仓是发布说明；数据完整版走 HF 申请审批后提供 ModelScope 入口，勿假定全部从 HF 可直接下载。检查模型卡与实际权重文件后再宣称可跑。 对 wiki 的映射：[详情](../../wiki/entities/paper-touch-in-the-loop.md#评测)。
3. 官方代码仓仅 README；数据集需申请后走 ModelScope；模型卡人工审批，快照无权重。 对 wiki 的映射：[详情](../../wiki/entities/paper-touch-in-the-loop.md#工程实践)。
