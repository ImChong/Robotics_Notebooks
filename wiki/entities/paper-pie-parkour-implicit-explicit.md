---
type: entity
tags: [paper, quadruped, locomotion, perception, depth, implicit-explicit-learning, parkour]
status: complete
updated: 2026-12-10
arxiv: "2408.13740"
summary: "PIE：将深度历史与本体历史用于隐式—显式状态估计和策略学习，面向腿式机器人的感知跑酷。"
original: ../../sources/papers/pie_arxiv_2408_13740.md
sources:
  - ../../sources/papers/pie_arxiv_2408_13740.md
  - ../../sources/blogs/humanoid_motion_intelligence_day2_locomotion_motion_priors_2026_10_03.md
related:
  - ../methods/pie-perceptive-locomotion.md
  - ../methods/dreamwaq.md
  - ./dreamwaq-plus.md
  - ./paper-hiking-in-the-wild.md
---

# PIE：腿式机器人的隐式—显式感知跑酷

**PIE**（*Parkour with Implicit-Explicit Learning Framework for Legged Robots*，[arXiv:2408.13740](https://arxiv.org/abs/2408.13740)）由浙江大学团队提出，研究深度感知与本体反馈如何共同支持腿式机器人穿越复杂地形。

## 一句话定义

**PIE：腿式机器人的隐式—显式感知跑酷**：PIE：将深度历史与本体历史用于隐式—显式状态估计和策略学习，面向腿式机器人的感知跑酷。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| PIE | Parkour with Implicit-Explicit Learning | 本文感知跑酷框架 |
| RL | Reinforcement Learning | 强化学习 |

## 为什么重要

- **研究与工程定位：** PIE：将深度历史与本体历史用于隐式—显式状态估计和策略学习，面向腿式机器人的感知跑酷。
- **知识网络作用：** 补充同类方法、系统边界与选型证据，支撑下游控制器或系统集成设计。

## 流程总览

以下按本页已归纳的机制与资料绘制，表示模块或阅读路径关系。

```mermaid
flowchart TD
    N0["深度历史"]
    N1["本体历史"]
    N2["显式物理量估计"]
    N3["隐式环境表示"]
    N4["感知跑酷策略"]
    N5["腿式动作"]
    N6["反馈"]
    N0 --> N2
    N1 --> N2
    N0 --> N3
    N1 --> N3
    N2 --> N4
    N3 --> N4
    N4 --> N5
    N5 --> N6
    N6 --> N1
```

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 一句话理解

让策略同时利用可解释的地形和运动估计，以及难以逐项标注的隐式环境线索。

## 方法要点

- 输入包括深度观测与本体历史。
- 显式估计分支学习与运动和地形有关的物理量；隐式分支压缩其他环境信息。
- 文章将 PIE 放在「提前看地形」路线中，与盲走 DreamWaQ 及点云历史路线 DreamWaQ++ 对照。

## 与方法页的关系

[PIE 感知行走方法页](../methods/pie-perceptive-locomotion.md)介绍机制；本页保留论文级标题、来源和独立阅读入口。

## 评测

文章将其作为深度与本体感知的腿式跑酷工作；评测平台和细分成功率请以论文原文为准。

## 与其他工作对比

与盲走 [DreamWaQ](../methods/dreamwaq.md) 相比，PIE加入深度历史；与 [DreamWaQ++](./dreamwaq-plus.md) 相比，两者采用不同的感知时序融合方式。

## 结论

PIE把深度与本体历史纳入同一感知跑酷策略，体现了显式估计与隐式表示的互补。

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- [pie-perceptive-locomotion](../methods/pie-perceptive-locomotion.md)
- [dreamwaq](../methods/dreamwaq.md)
- [dreamwaq-plus](./dreamwaq-plus.md)
- [机器人视觉感知栈选型闭环](../queries/robot-perception-stack-selection-loop.md) — 深度感知（隐式/显式地形估计）在感知栈选型中的位置

## 参考来源

- [arXiv:2408.13740](https://arxiv.org/abs/2408.13740)
- [Day 2 文章来源索引](../../sources/blogs/humanoid_motion_intelligence_day2_locomotion_motion_priors_2026_10_03.md)
- [pie_arxiv_2408_13740](../../sources/papers/pie_arxiv_2408_13740.md)

## 继续阅读

- [pie-perceptive-locomotion](../methods/pie-perceptive-locomotion.md)
- [dreamwaq](../methods/dreamwaq.md)
- [dreamwaq-plus](./dreamwaq-plus.md)
