---
type: entity
tags: [paper, curated-index, awesome-sim2real, longchao-sim2real]
status: complete
updated: 2027-01-02
arxiv: "2310.08710"
summary: "LongchaoDa AwesomeSim2Real 收录；分组 Transportation Environments。 本页是清单索引，细节以原文为准。"
related:
  - ../entities/awesome-sim2real.md
  - ../overview/lc-awesome-sim2real-technology-map.md
  - ../concepts/sim2real.md
  - ../methods/reinforcement-learning.md
  - ../tasks/locomotion.md
  - ../tasks/manipulation.md
sources:
  - ../../sources/papers/lc_awesome_sim2real_2310_08710_waymax-an-accelerated-data-driven-simula.md
  - ../../sources/papers/lc_awesome_sim2real_catalog.md
  - ../../sources/repos/awesome-sim2real.md
original: ../../sources/papers/lc_awesome_sim2real_2310_08710_waymax-an-accelerated-data-driven-simula.md
authors:
  - "Cole Gulino"
  - "Justin Fu"
  - "Wenjie Luo"
  - "George Tucker"
  - "Eli Bronstein"
  - "Yiren Lu"
  - "Jean Harb"
  - "Xinlei Pan"
  - "Yan Wang"
  - "Xiangyu Chen"
  - "John D. Co-Reyes"
  - "Rishabh Agarwal"
  - "Rebecca Roelofs"
  - "Yao Lu"
  - "Nico Montali"
  - "Paul Mougin"
  - "Zoey Yang"
  - "Brandyn White"
  - "Aleksandra Faust"
  - "Rowan McAllister"
  - "Dragomir Anguelov"
  - "Benjamin Sapp"
---

# Waymax

**Waymax: An Accelerated, Data-Driven Simulator for Large-Scale Autonomous Driving Research** 收录于 [AwesomeSim2Real](https://github.com/LongchaoDa/AwesomeSim2Real) **第 139/139** 篇，分组 **Transportation Environments**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2310.08710v1 作者元数据](https://arxiv.org/abs/2310.08710v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

LongchaoDa AwesomeSim2Real 收录；分组 Transportation Environments。 本页是清单索引，细节以原文为准。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 仿真策略迁移到真机 |
| MDP | Markov Decision Process | 状态–动作–转移–奖励形式化 |
| DR | Domain Randomization | 域随机化 |
| FM | Foundation Model | 大模型/基础模型增强迁移 |

## 为什么重要

- LongchaoDa AwesomeSim2Real 收录；分组 Transportation Environments。 本页是清单索引，细节以原文为准。
- 想横向对照同一分组的其他工作，可以从 [AwesomeSim2Real 技术地图](../overview/lc-awesome-sim2real-technology-map.md) 逐条展开。
- 顺着列表实体 [AwesomeSim2Real](../entities/awesome-sim2real.md) 与站内 Sim2Real 方法/任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    A["WOMD 真实驾驶日志场景<br/>roadgraph + 1 秒历史"] --> B["reset(scenario)<br/>初始化 state"]
    B --> C["仿真状态 state<br/>动态: 位置/速度/红绿灯<br/>静态: roadgraph/on-route 路径"]
    C --> D["observation 函数<br/>转到各 agent 自身坐标系"]
    D --> E["AV 策略<br/>IL / RL 用户自定义"]
    D --> F["其他 agent 模型<br/>IDM 反应式 / 日志回放"]
    E --> G["actions + validity mask"]
    F --> G
    G --> H["Dynamics 模型<br/>delta 或 bicycle 动作空间"]
    H --> I["step(state, action)<br/>下一状态"]
    I --> J["闭环 metrics<br/>碰撞/越界/运动学可行/ADE/路线进度"]
    I -->|"循环至 episode 结束"| C
```

图依据：论文 §3.1-3.5、§4.1（reset/step 接口）/ Fig.3（PlanningAgentEnvironment 回路）；整个 step 在 JAX 内编译（§4.2）。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 139/139 |
| 分组 | Transportation Environments |
| 出处 | 见清单 / 原文 |
| 论文 | <https://arxiv.org/abs/2310.08710> |

## 核心机制（归纳）

### 策展导读要点

LongchaoDa AwesomeSim2Real 收录；分组 Transportation Environments。 本页是清单索引，细节以原文为准。

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2310.08710) 为准。
- 横向对照请回到 [技术地图](../overview/lc-awesome-sim2real-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/lc-awesome-sim2real-technology-map.md) 的 **Transportation Environments** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome 列表可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Waymax」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Transportation Environments**；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 源码运行时序图

**不适用**：截至本次核查，未确认该论文公开发布了可独立运行且已检出审计的官方源码仓库（仅论文 PDF/项目页，或所列代码库为空/待发布/尚未检索审计）。

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

## 常见误区与局限

1. 不要把 Awesome 条目的分组标签当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[AwesomeSim2Real](../entities/awesome-sim2real.md)
- 技术地图：[AwesomeSim2Real 技术地图](../overview/lc-awesome-sim2real-technology-map.md)
- 方法/任务：[sim2real.md](../concepts/sim2real.md)、[locomotion.md](../tasks/locomotion.md)
- [Robot Simulation Integration · 机器人仿真环境集成](../methods/robot-simulation-integration.md)：对照基于真实日志数据构建可扩展仿真器并接入策略闭环评测的集成方法。

## 参考来源

- [`sources/papers/lc_awesome_sim2real_2310_08710_waymax-an-accelerated-data-driven-simula.md`](../../sources/papers/lc_awesome_sim2real_2310_08710_waymax-an-accelerated-data-driven-simula.md) — 本条目策展摘录
- [`sources/papers/lc_awesome_sim2real_catalog.md`](../../sources/papers/lc_awesome_sim2real_catalog.md) — 列表总表
- [`sources/repos/awesome-sim2real.md`](../../sources/repos/awesome-sim2real.md)
- 论文：<https://arxiv.org/abs/2310.08710>
- [arXiv PDF](https://arxiv.org/pdf/2310.08710)：已通读方法部分（实验与附录以略读为准）：§1-§5.1（引言、Simulator Features、Software API、运行时基准）；§5.3 基线实验仅略读

## 推荐继续阅读

- [AwesomeSim2Real 仓库](https://github.com/LongchaoDa/AwesomeSim2Real)
- [原文](https://arxiv.org/abs/2310.08710)
