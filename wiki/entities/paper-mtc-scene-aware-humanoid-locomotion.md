---
type: entity
tags: [paper, humanoid, locomotion, scene-understanding, learning-from-demonstration, motion-retargeting]
status: complete
updated: 2026-12-10
arxiv: "2609.21107"
summary: "Moving Through Clutter（MTC，arXiv:2609.21107）：从沉浸式人类示范学习带场景几何约束的人形穿行，兼顾脚下支撑与全身避碰。"
original: ../../sources/blogs/humanoid_motion_intelligence_day2_locomotion_motion_priors_2026_10_03.md
sources:
  - ../../sources/blogs/humanoid_motion_intelligence_day2_locomotion_motion_priors_2026_10_03.md
related:
  - ../concepts/motion-retargeting.md
  - ../tasks/humanoid-locomotion.md
  - ./paper-humanoidmimicgen.md
---

# Moving Through Clutter：场景感知的人形杂物穿行

**Moving Through Clutter（MTC）**（*Learning Scene-Aware Humanoid Locomotion through 3D Clutter from Immersive Human Demonstrations*，[arXiv:2609.21107](https://arxiv.org/abs/2609.21107)）研究人形如何在低矮结构和狭窄杂物空间中行走，同时避免头、躯干和四肢与环境碰撞。

## 一句话定义

**Moving Through Clutter：场景感知的人形杂物穿行**：Moving Through Clutter（MTC，arXiv:2609.21107）：从沉浸式人类示范学习带场景几何约束的人形穿行，兼顾脚下支撑与全身避碰。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| MTC | Moving Through Clutter | 论文提出的学习框架 |
| G1 | Unitree G1 | 文章中的人形机器人平台 |

## 为什么重要

- **研究与工程定位：** Moving Through Clutter（MTC，arXiv:2609.21107）：从沉浸式人类示范学习带场景几何约束的人形穿行，兼顾脚下支撑与全身避碰。
- **知识网络作用：** 补充同类方法、系统边界与选型证据，支撑下游控制器或系统集成设计。

## 流程总览

以下按本页已归纳的机制与资料绘制，表示模块或阅读路径关系。

```mermaid
flowchart TD
    N0["虚拟杂物场景"]
    N1["沉浸式人体示范"]
    N2["机器人重定向"]
    N3["三维场景几何"]
    N4["全身穿行策略训练"]
    N5["机器人执行"]
    N6["全身碰撞评测"]
    N0 --> N1
    N1 --> N2
    N0 --> N3
    N2 --> N4
    N3 --> N4
    N4 --> N5
    N5 --> N6
```

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 一句话理解

把完整三维场景和沉浸式人类穿行示范结合起来，让策略考虑全身轮廓，而非只看脚下地面。

## 方法要点

- 在程序化虚拟杂物场景采集沉浸式人体示范。
- 将人体动作重定向到机器人，并结合场景几何训练行走策略。
- 文章报告 Unitree G1 在低矮障碍与狭缝穿行上的仿真和真机演示。

## 与相邻工作

MTC把[动作重定向](../concepts/motion-retargeting.md)与三维场景约束接入移动策略；这和主要针对足底落脚的感知 locomotion 形成补充。

## 评测

文章报告 MTC-Challenge 无碰撞通过率约 70.2%，并展示 G1 低矮结构与狭缝穿行。

## 与其他工作对比

与主要关注足底落点的感知行走相比，MTC加入头、躯干和四肢周围的三维空间约束。

## 结论

MTC把三维场景几何和沉浸式动作示范用于全身穿行，而不只约束脚下落点。

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- [GMR: 通用动作重定向](../methods/motion-retargeting-gmr.md) — 人体示范转机器人参考时需同时保持场景避碰与支撑；可对照通用重定向约束，不推断本文采用 GMR 实现。

- [motion-retargeting](../concepts/motion-retargeting.md)
- [humanoid-locomotion](../tasks/humanoid-locomotion.md)
- [paper-deep-whole-body-parkour](./paper-deep-whole-body-parkour.md)

## 参考来源

- [arXiv:2609.21107](https://arxiv.org/abs/2609.21107)
- [作者项目页](https://xutong05.github.io/publication/mtc/)
- [Day 2 文章来源索引](../../sources/blogs/humanoid_motion_intelligence_day2_locomotion_motion_priors_2026_10_03.md)

## 继续阅读

- [motion-retargeting](../concepts/motion-retargeting.md)
- [humanoid-locomotion](../tasks/humanoid-locomotion.md)
- [paper-humanoidmimicgen](./paper-humanoidmimicgen.md)
