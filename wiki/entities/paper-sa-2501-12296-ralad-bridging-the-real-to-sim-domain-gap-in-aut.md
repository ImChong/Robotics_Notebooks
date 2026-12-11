---
type: entity
tags: [paper, curated-index, awesome-real2sim2real, sun254667-r2s2r]
status: complete
updated: 2026-10-06
arxiv: "2501.12296"
venue: "arXiv 2025"
summary: "A novel framework designed to bridge the real-to-sim gap at low cost"
related:
  - ../entities/awesome-real2sim2real.md
  - ../overview/sun-awesome-r2s2r-technology-map.md
  - ../methods/reinforcement-learning.md
  - ../methods/crisp-real2sim.md
  - ../tasks/locomotion.md
  - ../tasks/manipulation.md
original:
  - ../../sources/papers/sun_awesome_r2s2r_2501_12296_ralad-bridging-the-real-to-sim-domain-ga.md
sources:
  - ../../sources/papers/sun_awesome_r2s2r_2501_12296_ralad-bridging-the-real-to-sim-domain-ga.md
  - ../../sources/papers/sun_awesome_r2s2r_catalog.md
  - ../../sources/repos/awesome-real2sim2real.md
---

# RALAD

**RALAD: Bridging the Real-to-Sim Domain Gap in Autonomous Driving with Retrieval-Augmented Learning** 收录于 [Awesome-Real2Sim2Real](https://github.com/sun254667/Awesome-Real2Sim2Real) **第 056/063** 篇，分组 **Benchmarks Simulators & Datasets**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

A novel framework designed to bridge the real-to-sim gap at low cost

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 仿真策略迁移到真机 |
| Real2Sim | Real to Simulation | 真机数据重建/校准仿真 |
| R2S2R | Real2Sim2Real | 真机→仿真→真机闭环 |
| DR | Domain Randomization | 域随机化 |

## 为什么重要

- A novel framework designed to bridge the real-to-sim gap at low cost
- 想横向对照同一分组的其他工作，可以从 [Awesome-Real2Sim2Real 技术地图](../overview/sun-awesome-r2s2r-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome-Real2Sim2Real](../entities/awesome-real2sim2real.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    DR["真实数据集 D_r（如 KITTI）"] --> ENC
    DS["仿真数据集 D_s（CARLA）"] --> ENC["冻结的预训练模型编码器 g(·)<br/>提取真实特征 H 与仿真特征 H̃<br/>特征图展平为行向量"]
    ENC --> OT["全局特征级 Optimal Transport 检索<br/>单张仿真图特征与全部真实图特征逐一计算 OT<br/>均匀权重 + 熵正则，取距离最小者作最优匹配 H*"]
    OT --> CM["Convex Merge<br/>H 与匹配特征凸组合插值<br/>得到合并特征集合 D_m"]
    CM --> FT["微调：冻结除解码器外的全部层<br/>合并特征输入解码器，学习仿真到真实的特征映射"]
    FT --> OUT["域差距缩小后的模型<br/>在仿真数据上提升精度，同时保持真实数据表现"]
```

图依据：论文 §III-A / §III-B / §III-C 与 Fig. 2、Fig. 3、Fig. 4。注意：§III-C 原文称对“真实特征 H”与“最优匹配的仿真特征 H̃*”做凸组合，而 §III-A 称检索目标是为每个仿真特征图找最相近的真实特征图，二者表述不完全一致，图中以“匹配特征 H*”统称。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 056/063 |
| 分组 | Benchmarks Simulators & Datasets |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2501.12296> |

## 核心机制（归纳）

### 策展导读要点

A novel framework designed to bridge the real-to-sim gap at low cost

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2501.12296) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-r2s2r-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-r2s2r-technology-map.md) 的 **Benchmarks Simulators & Datasets** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「RALAD」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Benchmarks Simulators & Datasets**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **复现边界：** 本页作为策展清单索引节点，未独立公开可运行官方源码入口（见下方核查说明）；若官方后续发布可运行代码仓再补充入口分析。

### 源码运行时序图

**不适用**：已核对 arXiv:2501.12296 全文与清单记录，原文未提供可运行官方开源代码仓库与执行入口。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome-Real2Sim2Real](../entities/awesome-real2sim2real.md)
- 技术地图：[Awesome-Real2Sim2Real 技术地图](../overview/sun-awesome-r2s2r-technology-map.md)
- 方法/任务：[reinforcement-learning.md](../methods/reinforcement-learning.md)、[locomotion.md](../tasks/locomotion.md)

## 参考来源

- [`sources/papers/sun_awesome_r2s2r_2501_12296_ralad-bridging-the-real-to-sim-domain-ga.md`](../../sources/papers/sun_awesome_r2s2r_2501_12296_ralad-bridging-the-real-to-sim-domain-ga.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_r2s2r_catalog.md`](../../sources/papers/sun_awesome_r2s2r_catalog.md) — 列表总表
- [`sources/repos/awesome-real2sim2real.md`](../../sources/repos/awesome-real2sim2real.md)
- 论文：<https://arxiv.org/abs/2501.12296>
- [arXiv PDF](https://arxiv.org/pdf/2501.12296)：已通读方法部分（实验与附录以略读为准）：§I 引言末段、§III Methodology（A 问题建模、B 基于 OT 的检索增强学习、C Convex Merge and Fine-Tune）

## 推荐继续阅读

- [Awesome-Real2Sim2Real 仓库](https://github.com/sun254667/Awesome-Real2Sim2Real)
- [原文](https://arxiv.org/abs/2501.12296)
