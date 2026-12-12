---
type: entity
tags: [paper, curated-index, awesome-sim2real, longchao-sim2real]
status: complete
updated: 2026-12-12
venue: "IEEE/RSJ International Conference on Intelligent Robots and Systems"
summary: "LongchaoDa AwesomeSim2Real 收录；分组 Action / Action Delay。 本页是清单索引，细节以原文为准。"
related:
  - ../entities/awesome-sim2real.md
  - ../overview/lc-awesome-sim2real-technology-map.md
  - ../concepts/sim2real.md
  - ../methods/reinforcement-learning.md
  - ../tasks/locomotion.md
  - ../tasks/manipulation.md
sources:
  - ../../sources/papers/last500-20261212-0119-paper-as-004-control-delay-in-reinforcement-learning-for-real.md
  - ../../sources/papers/lc_awesome_sim2real_noarxiv_004_control-delay-in-reinforcement-learning.md
  - ../../sources/papers/lc_awesome_sim2real_catalog.md
  - ../../sources/repos/awesome-sim2real.md
original: ../../sources/papers/last500-20261212-0119-paper-as-004-control-delay-in-reinforcement-learning-for-real.md
---

# Control delay in reinforcement learning for real-time dynamic systems

**Control delay in reinforcement learning for real-time dynamic systems: A memoryless approach** 收录于 [AwesomeSim2Real](https://github.com/LongchaoDa/AwesomeSim2Real) **第 004/139** 篇，分组 **Action / Action Delay**。本页补入 IROS 作者全文的固定延时实验，区分环境控制延时和运行时计算耗时。

## 一句话定义

LongchaoDa AwesomeSim2Real 收录；分组 Action / Action Delay。 本页是清单索引，细节以原文为准。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 仿真策略迁移到真机 |
| MDP | Markov Decision Process | 状态–动作–转移–奖励形式化 |
| DR | Domain Randomization | 域随机化 |
| FM | Foundation Model | 大模型/基础模型增强迁移 |

## 为什么重要

- LongchaoDa AwesomeSim2Real 收录；分组 Action / Action Delay。 本页是清单索引，细节以原文为准。
- 想横向对照同一分组的其他工作，可以从 [AwesomeSim2Real 技术地图](../overview/lc-awesome-sim2real-technology-map.md) 逐条展开。
- 顺着列表实体 [AwesomeSim2Real](../entities/awesome-sim2real.md) 与站内 Sim2Real 方法/任务页，可以接回对应的学习主线。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 004/139 |
| 分组 | Action / Action Delay |
| 出处 | IEEE/RSJ International Conference on Intelligent Robots and Systems |
| 论文 | <https://ieeexplore.ieee.org/document/5650345> |

## 核心机制（归纳）

### 策展导读要点

LongchaoDa AwesomeSim2Real 收录；分组 Action / Action Delay。 本页是清单索引，细节以原文为准。

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

### 清单定位与阅读导航

```mermaid
flowchart LR
  LIST["AwesomeSim2Real 清单 (004/139)<br/>分组: Action / Action Delay"] --> NODE["Control delay in reinforcement learning for rea…<br/>(IEEE/RSJ International Conference on Intell…)<br/>(清单索引 · 细节以原文为准)"]
  NODE --> MAP["AwesomeSim2Real 技术地图"]
  NODE --> REL["Sim2Real / RL / 运动与操作"]
  NODE --> ORIG["原文 / 项目页<br/>(方法与实验核对入口)"]
```

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://ieeexplore.ieee.org/document/5650345) 为准。
- 横向对照请回到 [技术地图](../overview/lc-awesome-sim2real-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/lc-awesome-sim2real-technology-map.md) 的 **Action / Action Delay** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome 列表可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Control delay in reinforcement learning for real-time dynamic systems」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Action / Action Delay**；本页不自行推导新结论。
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

- [强化学习](../methods/reinforcement-learning.md) — 延伸阅读，理解策略优化、奖励与部署时延问题。
- 列表实体：[AwesomeSim2Real](../entities/awesome-sim2real.md)
- 技术地图：[AwesomeSim2Real 技术地图](../overview/lc-awesome-sim2real-technology-map.md)
- 方法/任务：[sim2real.md](../concepts/sim2real.md)、[locomotion.md](../tasks/locomotion.md)

## 参考来源

- [一手原文核对](../../sources/papers/last500-20261212-0119-paper-as-004-control-delay-in-reinforcement-learning-for-real.md)：图 7 的归一化固定延时 0.74 条件对比 dSARSA(λ) 与状态增广，曲线平均 60 次；结论是该两连杆仿真较快学习，而非在人形真机上完成验证。

- [`sources/papers/lc_awesome_sim2real_noarxiv_004_control-delay-in-reinforcement-learning.md`](../../sources/papers/lc_awesome_sim2real_noarxiv_004_control-delay-in-reinforcement-learning.md) — 本条目策展摘录
- [`sources/papers/lc_awesome_sim2real_catalog.md`](../../sources/papers/lc_awesome_sim2real_catalog.md) — 列表总表
- [`sources/repos/awesome-sim2real.md`](../../sources/repos/awesome-sim2real.md)
- 论文：<https://ieeexplore.ieee.org/document/5650345>

## 推荐继续阅读

- [AwesomeSim2Real 仓库](https://github.com/LongchaoDa/AwesomeSim2Real)
- [原文](https://ieeexplore.ieee.org/document/5650345)
