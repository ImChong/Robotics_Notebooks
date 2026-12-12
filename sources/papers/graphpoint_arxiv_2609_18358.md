# GraphPoint（arXiv:2609.18358）

> 来源归档（paper）

- **标题：** GraphPoint: Semantic Entity Graphs and Point Trajectories for Compositional Robot Manipulation
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2609.18358>
- **PDF：** <https://arxiv.org/pdf/2609.18358>
- **入库日期：** 2026-09-20
- **一句话说明：** CoMani Benchmark 测组合泛化；Semantic Entity Graph + gripper point trajectory + progress 预测驱动 subtask transition。

## 开源状态

- **待发布**（步骤 2.5 核查，2026-09-20）

## 核心摘录

1. **策展来源：** [senlanke 周更](../../sources/blogs/wechat_senlanke_weekly_manipulation_2026-09-14_18.md)
2. **机制：** Entity graph → point trajectories → robot geometry actions; progress for subtask transitions.

**对 wiki 的映射**

- [paper-graphpoint](../../wiki/entities/paper-graphpoint.md)

## 版本化原文复核

- **原文：** <https://arxiv.org/pdf/2609.18358v2>
- **核对范围：** §III–V、表 I–V 的受控任务与停止信号消融。
- **通读：** 已完成

复现固定初始场景并仅改变语义因素，分别报告 CoMani-Mod 的 SR、CoMani-Act 的动作一致成功率和 CoMani-Seq 的进度及成功；用 oracle 进度的 ES 与自己预测切换的 SS 做成两列。

表 II 中 OOD 修饰词 SR 为 80.0%（DP3 57.2%）；表 III 换成动作一致口径，GraphPoint 是 OOD 68.9%、ID 90.5%，同表 π₀.₅ 是 57.8%、97.6%。并非所有拆分都领先。
