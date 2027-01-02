---
type: entity
tags: [paper, curated-index, awesome-real2sim2real, sun254667-r2s2r]
status: complete
updated: 2027-01-02
arxiv: "2512.12437"
venue: "arXiv 2025"
summary: "Presents a more efficient and effective approach to training control-related tasks for humanoid robots using Reinforcement Learning"
related:
  - ../entities/awesome-real2sim2real.md
  - ../overview/sun-awesome-r2s2r-technology-map.md
  - ../methods/reinforcement-learning.md
  - ../methods/crisp-real2sim.md
  - ../tasks/locomotion.md
  - ../tasks/manipulation.md
sources:
  - ../../sources/papers/sun_awesome_r2s2r_2512_12437_sim2real-reinforcement-learning-for-socc.md
  - ../../sources/papers/sun_awesome_r2s2r_catalog.md
  - ../../sources/repos/awesome-real2sim2real.md
original: ../../sources/papers/sun_awesome_r2s2r_2512_12437_sim2real-reinforcement-learning-for-socc.md
authors:
  - "Jonathan Spraggett"
---

# Sim2Real Reinforcement Learning for Soccer Skills

**Sim2Real Reinforcement Learning for Soccer Skills** 收录于 [Awesome-Real2Sim2Real](https://github.com/sun254667/Awesome-Real2Sim2Real) **第 006/063** 篇，分组 **21 Reinforcement Learning-based Sim2Real**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2512.12437v1 作者元数据](https://arxiv.org/abs/2512.12437v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

Presents a more efficient and effective approach to training control-related tasks for humanoid robots using Reinforcement Learning

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 仿真策略迁移到真机 |
| Real2Sim | Real to Simulation | 真机数据重建/校准仿真 |
| R2S2R | Real2Sim2Real | 真机→仿真→真机闭环 |
| DR | Domain Randomization | 域随机化 |

## 为什么重要

- Presents a more efficient and effective approach to training control-related tasks for humanoid robots using Reinforcement Learning
- 想横向对照同一分组的其他工作，可以从 [Awesome-Real2Sim2Real 技术地图](../overview/sun-awesome-r2s2r-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome-Real2Sim2Real](../entities/awesome-real2sim2real.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
  ROB["Bez 机器人 URDF 模型\n(18 关节, 位置控制)"] --> ISAAC["Isaac Gym 并行仿真 (120 Hz)\n每回合: 任务 + 可选足球"]
  ISAAC --> OBS["观测向量: 关节位置/速度, 角速度/线速度,\n朝向目标单位向量, 球位置 (踢球), 足底接触 (可选)"]
  OBS --> PPO["PPO Actor-Critic (RL Games)\n策略 / 价值网络均为 400x200x100 全连接 ReLU"]
  PPO --> ACTION["动作: 18 维关节位置目标 → 电机"]
  ACTION --> ISAAC
  ISAAC --> RW["奖励: 踢球 / 行走 用任务奖励 + 课程 (Curriculum)"]
  MOCAP["CMU / SFU 动捕数据\nPoselib 重定向到 Bez 骨架"] --> AMP["跳跃: 仅模仿参考动作的奖励 (AMP 风格)"]
  RW --> PPO
  AMP --> PPO
  PPO --> DR["加入高斯噪声的域随机化再训练"]
  DR --> WEB["迁移到 Webots, 经 ROS 收发传感器与电机指令"]
```

图依据：论文（硕士论文）§4 仿真环境、§5 训练流程（5.1–5.6）、§6 技能规格（踢球 / 行走课程、跳跃的动捕模仿）

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 006/063 |
| 分组 | 21 Reinforcement Learning-based Sim2Real |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2512.12437> |

## 核心机制（归纳）

### 策展导读要点

Presents a more efficient and effective approach to training control-related tasks for humanoid robots using Reinforcement Learning

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2512.12437) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-r2s2r-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-r2s2r-technology-map.md) 的 **21 Reinforcement Learning-based Sim2Real** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Sim2Real Reinforcement Learning for Soccer Skills」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **21 Reinforcement Learning-based Sim2Real**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **AMP 对抗运动先验与足球技能课程训练**：依据 `arXiv:2512.12437`，针对人形踢球、行走与跳跃技能通过课程学习与 AMP 风格约束实现动态鲁棒的 Sim-to-Real 迁移，实机落地需标定足端碰撞摩擦与推力干扰裕度（清单未绑定源码仓）。

## 源码运行时序图

> 不适用：本条目为基于 `arXiv:2512.12437` 的论文实体节点，清单元数据未绑定可运行官方源码仓库，无源码入口可供绘制运行时序图。

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome-Real2Sim2Real](../entities/awesome-real2sim2real.md)
- 技术地图：[Awesome-Real2Sim2Real 技术地图](../overview/sun-awesome-r2s2r-technology-map.md)
- 方法/任务：[reinforcement-learning.md](../methods/reinforcement-learning.md)、[locomotion.md](../tasks/locomotion.md)

## 参考来源

- [`sources/papers/sun_awesome_r2s2r_2512_12437_sim2real-reinforcement-learning-for-socc.md`](../../sources/papers/sun_awesome_r2s2r_2512_12437_sim2real-reinforcement-learning-for-socc.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_r2s2r_catalog.md`](../../sources/papers/sun_awesome_r2s2r_catalog.md) — 列表总表
- [`sources/repos/awesome-real2sim2real.md`](../../sources/repos/awesome-real2sim2real.md)
- 论文：<https://arxiv.org/abs/2512.12437>
- [arXiv PDF](https://arxiv.org/pdf/2512.12437)：已通读方法部分（实验与附录以略读为准）：摘要、§4–§6、§7.4 与 §7.6 / §8 结论（§1–§3 背景与相关工作、其余实验分析略读）

## 推荐继续阅读

- [Awesome-Real2Sim2Real 仓库](https://github.com/sun254667/Awesome-Real2Sim2Real)
- [原文](https://arxiv.org/abs/2512.12437)
