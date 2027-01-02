---
type: entity
tags: [paper, humanoid, soccer, locomotion, multi-skill, reinforcement-learning]
status: complete
updated: 2027-01-02
arxiv: "2609.38852"
summary: "Locomotion-Grounded Humanoid Soccer（arXiv:2609.38852）：以通用行走策略为基础，逐步加入多方向踢球技能并训练技能切换。"
original: ../../sources/blogs/humanoid_motion_intelligence_day2_locomotion_motion_priors_2026_10_03.md
sources:
  - ../../sources/blogs/humanoid_motion_intelligence_day2_locomotion_motion_priors_2026_10_03.md
related:
  - ../tasks/humanoid-soccer.md
  - ../tasks/humanoid-locomotion.md
  - ./paper-skillx-humanoid-soccer.md
  - ./paper-banana-kick-humanoid-soccer.md
authors:
  - "Abu Hanif Muhammad Syarubany"
  - "Jaehyun Jang"
  - "Hwanhee Kim"
  - "Kyuwon Kim"
  - "Seungyeon Ryu"
  - "Chang D. Yoo"
institutions: [kaist]
---

# Locomotion-Grounded Humanoid Soccer：以行走为基础的多方向踢球

**Locomotion-Grounded Humanoid Soccer**（*Task-Gated Reinforcement Learning of a Multi-Directional Kicking Library*，[arXiv:2609.38852](https://arxiv.org/abs/2609.38852)）研究如何让人形在行走与踢球间切换，并保留不同方向的踢球能力。

> 署名核对（2027-01-02）：[arXiv:2609.38852v1 作者元数据](https://arxiv.org/abs/2609.38852v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

> 机构署名复核（2027-01-02）：[arXiv:2609.38852v1 同版本原文署名区](https://arxiv.org/html/2609.38852v1)，核对论文标题；明确匹配的已注册机构：KAIST。仅归一正式署名，不从邮箱、经费、产品名推断；未核定其他机构与逐作者关系。

## 一句话定义

**Locomotion-Grounded Humanoid Soccer：以行走为基础的多方向踢球**：Locomotion-Grounded Humanoid Soccer（arXiv:2609.38852）：以通用行走策略为基础，逐步加入多方向踢球技能并训练技能切换。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| RL | Reinforcement Learning | 强化学习 |
| G1 | Unitree G1 | 人形机器人平台 |

## 为什么重要

- **研究与工程定位：** Locomotion-Grounded Humanoid Soccer（arXiv:2609.38852）：以通用行走策略为基础，逐步加入多方向踢球技能并训练技能切换。
- **知识网络作用：** 补充同类方法、系统边界与选型证据，支撑下游控制器或系统集成设计。

## 流程总览

以下按本页已归纳的机制与资料绘制，表示模块或阅读路径关系。

```mermaid
flowchart TD
    N0["命令条件行走"]
    N1["重定向踢球技能"]
    N2["任务门控训练"]
    N3["共享可控运动状态"]
    N4["多方向踢球与切换"]
    N5["行走恢复"]
    N0 --> N2
    N1 --> N2
    N2 --> N3
    N3 --> N4
    N4 --> N5
    N5 --> N3
```

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 一句话理解

先训练可响应速度命令的行走策略，再把多个踢球技能接入同一可控运动状态。

## 方法要点

- 以通用命令条件行走策略作为运动底座。
- 用任务门控加入多方向踢球技能，并让技能共享可控的行走状态。
- 文章报告 Unitree G1 上七种重定向踢球动作与真机验证；详细指标应以论文为准。

## 与相邻工作

- [SkillX](./paper-skillx-humanoid-soccer.md)研究停球、盘带和射门的统一策略及技能交接。
- [Banana Kick](./paper-banana-kick-humanoid-soccer.md)针对脚球接触与弧线球奖励优化。

## 评测

Day 2 来源给出的静止球测试中，Noetix E1 前向、侧向、后向成功率分别为 46.9%、53.3%、20.0%；不可与不同任务的足球工作直接比较。

## 与其他工作对比

与 [SkillX](./paper-skillx-humanoid-soccer.md)的停球、盘带和射门统一策略不同，本篇强调通用行走策略作为多方向踢球技能的底座。

## 结论

该工作用可命令行走作为技能组合底座，研究多方向踢球与动作交接。

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- [Hierarchical Reinforcement Learning（分层强化学习，HRL）](../methods/hierarchical-reinforcement-learning.md) — 行走底座、踢球技能和任务门控可按分层接口理解，需区分单技能表现与切换后的足球任务效果。

- [humanoid-soccer](../tasks/humanoid-soccer.md)
- [paper-skillx-humanoid-soccer](./paper-skillx-humanoid-soccer.md)
- [paper-banana-kick-humanoid-soccer](./paper-banana-kick-humanoid-soccer.md)

## 参考来源

- [arXiv:2609.38852](https://arxiv.org/abs/2609.38852)
- [Day 2 文章来源索引](../../sources/blogs/humanoid_motion_intelligence_day2_locomotion_motion_priors_2026_10_03.md)

## 继续阅读

- [humanoid-soccer](../tasks/humanoid-soccer.md)
- [humanoid-locomotion](../tasks/humanoid-locomotion.md)
- [paper-skillx-humanoid-soccer](./paper-skillx-humanoid-soccer.md)
