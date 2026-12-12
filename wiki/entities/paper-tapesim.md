---
type: entity
tags: [paper, robotics, robot-learning]
status: complete
updated: 2026-10-07
project_id: tapesim
arxiv: "2609.28766"
related:
  - ../overview/humanoid-motion-intelligence-day6-engineering-deployment.md
  - ../concepts/sim2real.md
original:
  - ../../sources/papers/tapesim_arxiv_2609_28766.md
sources:
  - ../../sources/papers/tapesim_arxiv_2609_28766.md
  - ../../sources/blogs/humanoid_motion_intelligence_day6_engineering_deployment_2026_10_07.md
summary: "TAPESIM为机器人胶带分配任务提供高效的混合刚柔仿真。"
---

# TAPESIM: Efficient Simulation of Adhesive Tape Dispensing for Robotic Manipulation

TAPESIM为机器人胶带分配任务提供高效的混合刚柔仿真。

## 一句话定义

用可释放的刚性/团簇卷带与显式柔性条带、粘合约束混合建模，验证机器人取、贴、绕胶带任务。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| RL | Reinforcement Learning | 利用交互反馈优化机器人策略。 |
| Sim2Real | Simulation-to-Real | 将仿真训练或验证迁移至实体机器人。 |
| WBC | Whole-Body Control | 协调机器人全身自由度与任务约束。 |

## 为什么重要

TAPESIM为机器人胶带分配任务提供高效的混合刚柔仿真。 评读时应将问题、观测条件与执行接口一并记录，避免从单个演示或指标外推能力。

## 流程总览

```mermaid
flowchart TD
    A["卷绕胶带初始资产<br/>三角薄壳（StVK 膜弹性 + 离散壳弯曲），绕空心 hub 卷绕后零重力沉降"] --> B["划分 Rigid Cluster C / Advancing Collar L / 释放段 F<br/>大部分卷绕层用 6 自由度刚性簇表示"]
    B --> C["每个时间步：投影牛顿 + IPC 求解<br/>最小化 惯性 + 弹性 + 法向接触 + 摩擦（PCG 解线性系统）"]
    C --> D{"胶带-胶带 / 胶带-hub 粘附界面"}
    D -->|"Cohesive 模型"| E["持续强度 β 的粘附点-三角对<br/>附加 cohesive 能量项"]
    D -->|"可选 Releasable Bonds"| F["虚拟四面体 bond 能量替代接触/粘附/摩擦<br/>受拉超过 f_break 才释放"]
    E --> G["步末更新：界面历史 + 前沿推进"]
    F --> G
    G --> H["检测 collar 顶点是否偏离刚性运动<br/>通过则并入释放段 F，簇缩小，collar 补齐"]
    H -->|"下一时间步"| C
    C --> I["自由带段切割<br/>刀-胶带峰值压强连续两步达阈值后重新三角化"]
```

图依据：论文 §III-A 至 §III-D（Eq.1–7）/ Fig.1。

## 方法栈

将胶带卷大部分表示为刚性簇，仅对释放前沿和展开带段保留变形，以降低计算开销。

## 实验与评测

**原文证据核对：** 五条实机 Stick 轨迹回放中，Coh-F 的带芯误差 22.96 px，Coh-R 17.57 px，Bond-R 16.28 px。闭环图 6 的 Peel/Stick/Wrap 分母分别为 100/71/55，任务间稳定性排序不同。

评测聚焦胶带分配仿真；复现需分别检查释放、粘附、拉伸和剥离行为。

## 与其他工作对比

较全柔性体仿真更省计算，但材料和剥离条件迁移仍需验证。

## 工程实践

先做相同起始贴带状态的成对仿真/实机比较，区分视觉轨迹误差、总体成功率和逐实例预测一致性。

当前归档仅核实到arXiv入口，未核实可运行官方代码。

## 源码运行时序图

**不适用**：当前没有核实到该论文的可运行官方训练、推理或部署入口。

## 结论

**一句话总判：** TAPESIM为机器人胶带分配任务提供高效的混合刚柔仿真。

1. 核对方法实际改变的是数据、表征、规划、控制还是评测。
2. 只把论文覆盖的任务、平台与扰动范围当作证据。
3. 复现前确认代码、权重、数据许可和硬件依赖状态。

## 局限与风险

真机和仿真使用相同的胶带产品和相近放置区域，不能外推任意胶材、张力与剥离工艺。

较全柔性体仿真更省计算，但材料和剥离条件迁移仍需验证。 当前导读以用户提供的文章和预印本题录为索引；详细配置与结果应核对论文全文。

## 关联页面

- [Day 6 导读](../overview/humanoid-motion-intelligence-day6-engineering-deployment.md)
- [Sim2Real](../concepts/sim2real.md)
- [Engineering Simulation and Verification Workflow · 工程仿真建模与验证流程](../methods/engineering-simulation-workflow.md)：TAPESIM 通过刚性簇与可变形前沿的混合刚柔物理仿真建模胶带释放、粘附剥离与切割过程。
- [Manipulation](../tasks/manipulation.md)：该工作针对机器人胶带分配与贴合这一高难度柔顺物体操作任务提供高效物理仿真验证平台。

## 参考来源

- [论文原文归档](../../sources/papers/tapesim_arxiv_2609_28766.md)

- [Day 6 原文归档](../../sources/blogs/humanoid_motion_intelligence_day6_engineering_deployment_2026_10_07.md)
- [arXiv:2609.28766](https://arxiv.org/abs/2609.28766)
- [arXiv PDF](https://arxiv.org/pdf/2609.28766)：已通读方法部分（实验与附录以略读为准）：摘要、§I 引言、§III 方法（A–D）、§IV 评测设定

## 推荐继续阅读

- [Day 6 导读](../overview/humanoid-motion-intelligence-day6-engineering-deployment.md)
