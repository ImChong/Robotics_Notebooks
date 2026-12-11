---
type: entity
tags: [paper, curated-index, awesome-real2sim2real, sun254667-r2s2r]
status: complete
updated: 2026-10-06
arxiv: "2510.17709"
venue: "arXiv 2025"
summary: "Derives and validates mathematical tools needed to develop bi-level RL algorithms that close the Sim2Real performance gap by directly adapting simulator parameters based on real-world performance"
related:
  - ../entities/awesome-real2sim2real.md
  - ../overview/sun-awesome-r2s2r-technology-map.md
  - ../methods/reinforcement-learning.md
  - ../methods/crisp-real2sim.md
  - ../tasks/locomotion.md
  - ../tasks/manipulation.md
original:
  - ../../sources/papers/sun_awesome_r2s2r_2510_17709_closing-the-sim2real-performance-gap-in.md
sources:
  - ../../sources/papers/sun_awesome_r2s2r_2510_17709_closing-the-sim2real-performance-gap-in.md
  - ../../sources/papers/sun_awesome_r2s2r_catalog.md
  - ../../sources/repos/awesome-real2sim2real.md
---

# Closing the Sim2Real Performance Gap in RL

**Closing the Sim2Real Performance Gap in RL** 收录于 [Awesome-Real2Sim2Real](https://github.com/sun254667/Awesome-Real2Sim2Real) **第 001/063** 篇，分组 **21 Reinforcement Learning-based Sim2Real**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Derives and validates mathematical tools needed to develop bi-level RL algorithms that close the Sim2Real performance gap by directly adapting simulator parameters based on real-world performance（arXiv 当前版本题为《Bi-Level Reinforcement Learning Pathway for Sim-to-Real Optimality》；本页沿用清单所列题名）

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 仿真策略迁移到真机 |
| Real2Sim | Real to Simulation | 真机数据重建/校准仿真 |
| R2S2R | Real2Sim2Real | 真机→仿真→真机闭环 |
| DR | Domain Randomization | 域随机化 |

## 为什么重要

- Derives and validates mathematical tools needed to develop bi-level RL algorithms that close the Sim2Real performance gap by directly adapting simulator parameters based on real-world performance
- 想横向对照同一分组的其他工作，可以从 [Awesome-Real2Sim2Real 技术地图](../overview/sun-awesome-r2s2r-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome-Real2Sim2Real](../entities/awesome-real2sim2real.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    A["初始化 仿真参数 θ、策略 π_ϕ、critic"] --> B["内层：在仿真 P_θ, R_θ 中用 SPG / PPO 训练 π_ϕ（N 步）"]
    B --> C["在仿真中 rollout 收集 (s, a, s+, R)"]
    C --> D["经隐函数定理 IFT 计算灵敏度 ∇θϕ（Eq. 11）"]
    B --> E["在真实系统 P 上 rollout π_ϕ 收集 (s, a, s+, r)"]
    E --> F["外层：估计真实回报 / advantage"]
    D --> G["更新 θ：外层策略梯度 Eq. 7a（链式法则乘 ∇θϕ）"]
    F --> G
    G -->|"下一轮 bi-level 迭代"| B
```

图依据：论文 §5 Bi-level RL（Algorithm 1 / Algorithm 2 与 Eq. 4–11）、Fig. 1（标准 sim-to-real RL 与 bi-level RL 对比）。arXiv 页面标题为 Closing the Sim2Real Performance Gap in RL，PDF 当前版本题为 Bi-Level Reinforcement Learning Pathway for Sim-to-Real Optimality。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 001/063 |
| 分组 | 21 Reinforcement Learning-based Sim2Real |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2510.17709> |

## 核心机制（归纳）

### 策展导读要点

Derives and validates mathematical tools needed to develop bi-level RL algorithms that close the Sim2Real performance gap by directly adapting simulator parameters based on real-world performance

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2510.17709) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-r2s2r-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-r2s2r-technology-map.md) 的 **21 Reinforcement Learning-based Sim2Real** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Closing the Sim2Real Performance Gap in RL」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **21 Reinforcement Learning-based Sim2Real**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **复现边界：** 本页作为策展清单索引节点，未独立公开可运行官方源码入口（见下方核查说明）；若官方后续发布可运行代码仓再补充入口分析。

### 源码运行时序图

**不适用**：已核对 arXiv:2510.17709 全文与清单记录，原文未提供可运行官方开源代码仓库与执行入口。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome-Real2Sim2Real](../entities/awesome-real2sim2real.md)
- 技术地图：[Awesome-Real2Sim2Real 技术地图](../overview/sun-awesome-r2s2r-technology-map.md)
- 方法/任务：[reinforcement-learning.md](../methods/reinforcement-learning.md)、[locomotion.md](../tasks/locomotion.md)

## 参考来源

- [`sources/papers/sun_awesome_r2s2r_2510_17709_closing-the-sim2real-performance-gap-in.md`](../../sources/papers/sun_awesome_r2s2r_2510_17709_closing-the-sim2real-performance-gap-in.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_r2s2r_catalog.md`](../../sources/papers/sun_awesome_r2s2r_catalog.md) — 列表总表
- [`sources/repos/awesome-real2sim2real.md`](../../sources/repos/awesome-real2sim2real.md)
- 论文：<https://arxiv.org/abs/2510.17709>
- [arXiv PDF](https://arxiv.org/pdf/2510.17709)：已通读方法部分（实验与附录以略读为准）：§4 Sim-to-Real Optimality、§5 Bi-level RL（5.1–5.3，含 Algorithm 1/2）
- 核对（2026-11-02）：查 arXiv 摘要页版本史：v1（2025-10-20）题 Closing the Sim2Real Performance Gap in RL，v2（2026-08-05，现行）改题；本页题名对应 v1；已补题名变化说明；本次只核对版本史与题名，流程图及方法细节未重读，沿用此前核对。

## 推荐继续阅读

- [Awesome-Real2Sim2Real 仓库](https://github.com/sun254667/Awesome-Real2Sim2Real)
- [原文](https://arxiv.org/abs/2510.17709)
