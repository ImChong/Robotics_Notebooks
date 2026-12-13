---
type: entity
tags: [paper, curated-index, awesome-sim2real, longchao-sim2real]
status: complete
updated: 2026-12-13
doi: "10.1109/ACCESS.2023.3249572"
venue: "IEEE Access"
summary: "在 Godot 中通过域随机化和噪声训练三自由度 Stewart 平台滚珠居中策略，并比较仿真与实体平台结果。"
related:
  - ../entities/awesome-sim2real.md
  - ../overview/lc-awesome-sim2real-technology-map.md
  - ../concepts/sim2real.md
  - ../methods/reinforcement-learning.md
  - ../tasks/manipulation.md
sources:
  - ../../sources/papers/lc_awesome_sim2real_noarxiv_045_bridging-the-reality-gap-between-virtual.md
  - ../../sources/papers/lc_awesome_sim2real_catalog.md
  - ../../sources/repos/awesome-sim2real.md
original: ../../sources/papers/lc_awesome_sim2real_noarxiv_045_bridging-the-reality-gap-between-virtual.md
---

# 用强化学习缩小仿真到实机的差距 | Bridging the Reality Gap Between Virtual and Physical Environments Through Reinforcement Learning

Mahesh Ranaweera 与 Qusay H. Mahmoud（Ontario Tech University），*IEEE Access* 11，19914–19927，2023。[正式 DOI](https://doi.org/10.1109/ACCESS.2023.3249572)。

## 一句话定义

把三自由度倾斜平台上的滚珠推回中心，比较模拟环境随机化和额外噪声能否改善同一个控制任务的实机迁移。

## 英文缩写速查

| 缩写 | 英文全称 | 本文含义 |
|---|---|---|
| RL | Reinforcement Learning | 根据滚珠居中奖励学习平台动作 |
| DoF | Degrees of Freedom | 平台受控自由度 |
| DR | Domain Randomization | 在仿真训练时改变视觉或物理条件 |

## 为什么重要

视觉输入差异和执行器误差都会造成迁移失败。本文在同一机械任务上分开评估有无随机化及噪声，且保留仿真和实体两个结果。

## 核心机制

Q-learning 读原始图像；Actor-Critic 读由图像预处理得到的滚珠位置和运动特征。在 Godot 仿真中改变画面条件、起始位置和物理或动作扰动，再在实体 Stewart 平台上评估。

```mermaid
flowchart LR
    A["Godot 三自由度平台"] --> B["训练条件：基础、随机化或加噪"]
    B --> C["像素或滚珠状态特征"]
    C --> D["强化学习控制器"]
    D --> E["仿真与实体分别评估"]
```

## 评测与指标

作者在 §IV 和表 2–3 对照模拟与实物任务。在文章报告口径下，随机化加噪的 Q-learning 为仿真 **89.55%**、实体 **78.56%**；使用动作噪声和滚珠状态特征的 Actor-Critic 为 **99.49%**、**81.88%**。这些是论文报告的成功率，不能把小数直接倒算成 20 次实验的二元成功个数。

## 与其他工作对比

表 3 对照的 IMPALA 来自另一项指向目标球的工作，不是相同滚珠居中任务上的随机对照。本文两种策略的观测也不同，不能把其差距单独归因于学习算法。

## 工程实践与局限

作者将摩擦、舵机回差、相机对位等列为潜在差距，未针对每一项做独立因果归因。未核实独立可运行的官方仓库，因此不画源码时序；本次未执行代码或硬件。

## 结论

在这个台架任务上，作者报告随机化和噪声改善了迁移表现，但未消除仿真与实物的差距。重现实验时应分别记录两种条件的指标和评测回合定义。

## 关联页面

- [仿真到现实](../concepts/sim2real.md) · [强化学习](../methods/reinforcement-learning.md) · [机器人操作](../tasks/manipulation.md)
- [AwesomeSim2Real 技术地图](../overview/lc-awesome-sim2real-technology-map.md)：第 045/139 篇。

## 参考来源

- [一手文献归档](../../sources/papers/lc_awesome_sim2real_noarxiv_045_bridging-the-reality-gap-between-virtual.md) · [公开发表全文](https://www.researchgate.net/publication/368969934_Bridging_the_Reality_Gap_Between_Virtual_and_Physical_Environments_Through_Reinforcement_Learning) · [IEEE 题录](https://ieeexplore.ieee.org/document/10054009)

## 推荐继续阅读

先看 Fig. 1–2 的迁移与计分设置，再核对表 2–3 与 §V 对相机和执行器差异的讨论。
