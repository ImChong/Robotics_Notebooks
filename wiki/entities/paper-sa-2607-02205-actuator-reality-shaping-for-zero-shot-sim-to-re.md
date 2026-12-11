---
type: entity
tags: [paper, curated-index, awesome-real2sim2real, sun254667-r2s2r]
status: complete
updated: 2026-10-06
arxiv: "2607.02205"
venue: "arXiv 2026"
summary: "Shapes the closed-loop behavior of physical actuators to match idealized second-order reference dynamics used in simulation. Offers an alternative to making simulators more realistic by shaping reality to match simulatio"
related:
  - ../entities/awesome-real2sim2real.md
  - ../overview/sun-awesome-r2s2r-technology-map.md
  - ../methods/reinforcement-learning.md
  - ../methods/crisp-real2sim.md
  - ../tasks/locomotion.md
  - ../tasks/manipulation.md
original:
  - ../../sources/papers/sun_awesome_r2s2r_2607_02205_actuator-reality-shaping-for-zero-shot-s.md
sources:
  - ../../sources/papers/sun_awesome_r2s2r_2607_02205_actuator-reality-shaping-for-zero-shot-s.md
  - ../../sources/papers/sun_awesome_r2s2r_catalog.md
  - ../../sources/repos/awesome-real2sim2real.md
---

# Actuator Reality Shaping for Zero-Shot Sim-to-Real Robot Learning

**Actuator Reality Shaping for Zero-Shot Sim-to-Real Robot Learning** 收录于 [Awesome-Real2Sim2Real](https://github.com/sun254667/Awesome-Real2Sim2Real) **第 007/063** 篇，分组 **22 Zero-Shot Sim2Real**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Shapes the closed-loop behavior of physical actuators to match idealized second-order reference dynamics used in simulation. Offers an alternative to making simulators more realistic by shaping reality to match simulation

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 仿真策略迁移到真机 |
| Real2Sim | Real to Simulation | 真机数据重建/校准仿真 |
| R2S2R | Real2Sim2Real | 真机→仿真→真机闭环 |
| DR | Domain Randomization | 域随机化 |

## 为什么重要

- Shapes the closed-loop behavior of physical actuators to match idealized second-order reference dynamics used in simulation. Offers an alternative to making simulators more realistic by shaping reality to match simulation
- 想横向对照同一分组的其他工作，可以从 [Awesome-Real2Sim2Real 技术地图](../overview/sun-awesome-r2s2r-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome-Real2Sim2Real](../entities/awesome-real2sim2real.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TB
  subgraph TRAIN["仿真训练"]
    POL["RL 策略 π (PPO, IsaacLab)<br/>输出目标关节角 θ̄"] --> REFSIM["仿真关节 = 理想二阶参考模型<br/>I_sim θ̈ = Kp(θ̄−θ) − Dθ̇ + f"]
  end
  subgraph REAL["真机：每关节 Actuator Reality Shaping（500 Hz 驱动层）"]
    G["策略目标关节角 θ̄"] --> OUT["位置外环 2-DoF 控制器<br/>前馈 F1 = 二阶参考响应 + PID 反馈"]
    OUT -->|"目标关节速度"| IN["速度内环 2-DoF 控制器<br/>前馈 F2 + PID 反馈"]
    IN --> CUR["指令电流"]
    DOB["干扰观测器 DOB<br/>由指令力矩与测得速度估计扰动力矩 (低通滤波)"] -->|"减去补偿力矩"| CUR
    CUR --> MOTOR["真实电机 + 减速器<br/>(外部负载、摩擦、齿槽扰动)"]
    MOTOR -->|"测得 θ, θ̇"| OUT
    MOTOR --> IN
    MOTOR --> DOB
  end
  REFSIM -.->|"闭环响应对齐到同一参考模型"| OUT
  POL ==>|"同一策略，零样本部署，无需任务级微调"| G
```

图依据：论文 §3 Problem Formulation、§4 Method / Fig.2

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 007/063 |
| 分组 | 22 Zero-Shot Sim2Real |
| 出处 | arXiv 2026 |
| 论文 | <https://arxiv.org/abs/2607.02205> |

## 核心机制（归纳）

### 策展导读要点

Shapes the closed-loop behavior of physical actuators to match idealized second-order reference dynamics used in simulation. Offers an alternative to making simulators more realistic by shaping reality to match simulation

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2607.02205) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-r2s2r-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-r2s2r-technology-map.md) 的 **22 Zero-Shot Sim2Real** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Actuator Reality Shaping for Zero-Shot Sim-to-Real Robot Learning」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **22 Zero-Shot Sim2Real**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **复现边界：** 本页作为策展清单索引节点，未独立公开可运行官方源码入口（见下方核查说明）；若官方后续发布可运行代码仓再补充入口分析。

### 源码运行时序图

**不适用**：已核对 arXiv:2607.02205 全文与清单记录，原文未提供可运行官方开源代码仓库与执行入口。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome-Real2Sim2Real](../entities/awesome-real2sim2real.md)
- 技术地图：[Awesome-Real2Sim2Real 技术地图](../overview/sun-awesome-r2s2r-technology-map.md)
- 方法/任务：[reinforcement-learning.md](../methods/reinforcement-learning.md)、[locomotion.md](../tasks/locomotion.md)

## 参考来源

- [`sources/papers/sun_awesome_r2s2r_2607_02205_actuator-reality-shaping-for-zero-shot-s.md`](../../sources/papers/sun_awesome_r2s2r_2607_02205_actuator-reality-shaping-for-zero-shot-s.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_r2s2r_catalog.md`](../../sources/papers/sun_awesome_r2s2r_catalog.md) — 列表总表
- [`sources/repos/awesome-real2sim2real.md`](../../sources/repos/awesome-real2sim2real.md)
- 论文：<https://arxiv.org/abs/2607.02205>
- [arXiv PDF](https://arxiv.org/pdf/2607.02205)：已通读方法部分（实验与附录以略读为准）：摘要、§3 Problem Formulation、§4 Method、§5 实验设置

## 推荐继续阅读

- [机器人论文阅读笔记：Actuator Reality Shaping for Zero-Shot Sim-to-Real Robot Learning](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/10_Sim-to-Real/Actuator_Reality_Shaping_for_Zero-Shot_Sim-to-Real_Robot_Learning/Actuator_Reality_Shaping_for_Zero-Shot_Sim-to-Real_Robot_Learning.html)
- [Awesome-Real2Sim2Real 仓库](https://github.com/sun254667/Awesome-Real2Sim2Real)
- [原文](https://arxiv.org/abs/2607.02205)
