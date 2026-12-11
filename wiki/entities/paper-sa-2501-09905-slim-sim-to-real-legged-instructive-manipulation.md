---
type: entity
tags: [paper, curated-index, awesome-real2sim2real, sun254667-r2s2r]
status: complete
updated: 2026-10-06
arxiv: "2501.09905"
venue: "arXiv 2025"
summary: "Presents a low-cost legged mobile manipulation system that solves long-horizon real-world tasks, trained by reinforcement learning purely in simulation. A single policy autonomously solves long-horizon tasks involving se"
related:
  - ../entities/awesome-real2sim2real.md
  - ../overview/sun-awesome-r2s2r-technology-map.md
  - ../methods/reinforcement-learning.md
  - ../methods/crisp-real2sim.md
  - ../tasks/locomotion.md
  - ../tasks/manipulation.md
original:
  - ../../sources/papers/sun_awesome_r2s2r_2501_09905_slim-sim-to-real-legged-instructive-mani.md
sources:
  - ../../sources/papers/sun_awesome_r2s2r_2501_09905_slim-sim-to-real-legged-instructive-mani.md
  - ../../sources/papers/sun_awesome_r2s2r_catalog.md
  - ../../sources/repos/awesome-real2sim2real.md
---

# SLIM

**SLIM: Sim-to-Real Legged Instructive Manipulation via Long-Horizon Visuomotor Learning** 收录于 [Awesome-Real2Sim2Real](https://github.com/sun254667/Awesome-Real2Sim2Real) **第 003/063** 篇，分组 **21 Reinforcement Learning-based Sim2Real**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Presents a low-cost legged mobile manipulation system that solves long-horizon real-world tasks, trained by reinforcement learning purely in simulation. A single policy autonomously solves long-horizon tasks involving search, move to, grasp, transport, and drop into, achieving nearly 80% real-world success

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 仿真策略迁移到真机 |
| Real2Sim | Real to Simulation | 真机数据重建/校准仿真 |
| R2S2R | Real2Sim2Real | 真机→仿真→真机闭环 |
| DR | Domain Randomization | 域随机化 |

## 为什么重要

- Presents a low-cost legged mobile manipulation system that solves long-horizon real-world tasks, trained by reinforcement learning purely in simulation. A single policy autonomously solves long-horizon tasks involving search, move to, grasp, transport, and drop into, achieving nearly 80% real-world success
- 想横向对照同一分组的其他工作，可以从 [Awesome-Real2Sim2Real 技术地图](../overview/sun-awesome-r2s2r-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome-Real2Sim2Real](../entities/awesome-real2sim2real.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    S1["阶段一：低层运动策略<br/>RL 训练跟踪线/角速度指令<br/>训练后冻结"] --> S2
    S2["阶段二：高层教师策略<br/>特权物体状态 + 子任务 id k<br/>K 个子任务网络，渐进式策略扩展 PEX"] --> S3
    S3["阶段三：学生视觉运动策略<br/>语言指令 + 腕部 RGB + 本体感知<br/>U-Net(FiLM) 预测分割与深度<br/>SAC + 蒸馏损失，混合 rollout"]
    S2 -- "行为蒸馏" --> S3
    S3 --> H["高层输出"]
    H --> ARM["机械臂/夹爪控制信号<br/>直接送臂驱动"]
    H --> LOC["移动指令 c<br/>前向与角速度"]
    LOC --> LOW["冻结的低层策略<br/>输出四足腿关节目标"]
    S1 -.-> LOW
    S3 -.-> R["仿真到实机部署<br/>动力学与视觉 gap 缩减"]
```

图依据：论文 §III、§IV、§V 与 Fig. 2 / Fig. 4。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 003/063 |
| 分组 | 21 Reinforcement Learning-based Sim2Real |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2501.09905> |

## 核心机制（归纳）

### 策展导读要点

Presents a low-cost legged mobile manipulation system that solves long-horizon real-world tasks, trained by reinforcement learning purely in simulation. A single policy autonomously solves long-horizon tasks involving search, move to, grasp, transport, and drop into, achieving nearly 80% real-world success

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2501.09905) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-r2s2r-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-r2s2r-technology-map.md) 的 **21 Reinforcement Learning-based Sim2Real** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「SLIM」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **21 Reinforcement Learning-based Sim2Real**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **复现边界：** 本页作为策展清单索引节点，未独立公开可运行官方源码入口（见下方核查说明）；若官方后续发布可运行代码仓再补充入口分析。

### 源码运行时序图

**不适用**：已核对 arXiv:2501.09905 全文与清单记录，原文未提供可运行官方开源代码仓库与执行入口。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome-Real2Sim2Real](../entities/awesome-real2sim2real.md)
- 技术地图：[Awesome-Real2Sim2Real 技术地图](../overview/sun-awesome-r2s2r-technology-map.md)
- 方法/任务：[reinforcement-learning.md](../methods/reinforcement-learning.md)、[locomotion.md](../tasks/locomotion.md)

## 参考来源

- [`sources/papers/sun_awesome_r2s2r_2501_09905_slim-sim-to-real-legged-instructive-mani.md`](../../sources/papers/sun_awesome_r2s2r_2501_09905_slim-sim-to-real-legged-instructive-mani.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_r2s2r_catalog.md`](../../sources/papers/sun_awesome_r2s2r_catalog.md) — 列表总表
- [`sources/repos/awesome-real2sim2real.md`](../../sources/repos/awesome-real2sim2real.md)
- 论文：<https://arxiv.org/abs/2501.09905>
- [arXiv PDF](https://arxiv.org/pdf/2501.09905)：已通读方法部分（实验与附录以略读为准）：§III-§VII 与 Fig. 2-4；§VIII 实验与附录略读

## 推荐继续阅读

- [Awesome-Real2Sim2Real 仓库](https://github.com/sun254667/Awesome-Real2Sim2Real)
- [原文](https://arxiv.org/abs/2501.09905)
