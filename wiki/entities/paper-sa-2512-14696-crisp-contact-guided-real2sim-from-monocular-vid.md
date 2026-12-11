---
type: entity
tags: [paper, curated-index, awesome-real2sim2real, sun254667-r2s2r]
status: complete
updated: 2026-10-06
arxiv: "2512.14696"
venue: "NeurIPS 2025"
summary: "Recovers simulatable human motion and scene geometry from monocular video. Reduces motion tracking failure rates from 55.2% to 6.9% on human-centric video benchmarks, while delivering 43% faster RL simulation throughput."
related:
  - ../entities/awesome-real2sim2real.md
  - ../overview/sun-awesome-r2s2r-technology-map.md
  - ../methods/reinforcement-learning.md
  - ../methods/crisp-real2sim.md
  - ../tasks/locomotion.md
  - ../tasks/manipulation.md
original:
  - ../../sources/papers/sun_awesome_r2s2r_2512_14696_crisp-contact-guided-real2sim-from-monoc.md
sources:
  - ../../sources/papers/sun_awesome_r2s2r_2512_14696_crisp-contact-guided-real2sim-from-monoc.md
  - ../../sources/papers/sun_awesome_r2s2r_catalog.md
  - ../../sources/repos/awesome-real2sim2real.md
---

# CRISP

**CRISP: Contact-Guided Real2Sim from Monocular Video with Planar Scene Primitives** 收录于 [Awesome-Real2Sim2Real](https://github.com/sun254667/Awesome-Real2Sim2Real) **第 024/063** 篇，分组 **31 Real2Sim from Video**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Recovers simulatable human motion and scene geometry from monocular video. Reduces motion tracking failure rates from 55.2% to 6.9% on human-centric video benchmarks, while delivering 43% faster RL simulation throughput. Achieves over 97% success rate on benchmarks

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 仿真策略迁移到真机 |
| Real2Sim | Real to Simulation | 真机数据重建/校准仿真 |
| R2S2R | Real2Sim2Real | 真机→仿真→真机闭环 |
| DR | Domain Randomization | 域随机化 |

## 为什么重要

- Recovers simulatable human motion and scene geometry from monocular video. Reduces motion tracking failure rates from 55.2% to 6.9% on human-centric video benchmarks, while delivering 43% faster RL simulation throughput. Achieves over 97% success rate on benchmarks
- 想横向对照同一分组的其他工作，可以从 [Awesome-Real2Sim2Real 技术地图](../overview/sun-awesome-r2s2r-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome-Real2Sim2Real](../entities/awesome-real2sim2real.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
  V["单目人类视频 (人与静态场景交互)"] --> INIT["MegaSAM (深度估计换为 MoGe)\n相机内外参 + 稠密点云 P"]
  V --> GV["GVHMR\nSMPL 人体网格, 用相机位姿提升到世界系"]
  INIT --> SCALE["以人体尺度恢复度量尺度点云"]
  GV --> SCALE
  SCALE --> PLANE["法向 K-means 聚类 → DBSCAN 空间拆分\n→ 光流跨帧合并 → RANSAC 拟合平面\n得到约 50 个凸平面 cuboid 基元"]
  GV --> CONTACT["InteractVLM 预测 SMPL 顶点接触\n时间-运动学过滤"]
  CONTACT --> COMP["接触点补全被遮挡的支撑面几何"]
  PLANE --> SCENE["可仿真场景几何"]
  COMP --> SCENE
  SCENE --> RL["Isaac Gym 中 PPO 训练人形运动跟踪策略\n(MaskedMimic 式观测 / 动作 / 奖励)"]
  GV --> RL
  RL --> OUT["物理可行的人体运动 + 交互环境"]
```

图依据：论文 §3.1–§3.4 / Fig.3、附录 B–C 算法

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 024/063 |
| 分组 | 31 Real2Sim from Video |
| 出处 | NeurIPS 2025 |
| 论文 | <https://arxiv.org/abs/2512.14696> |

## 核心机制（归纳）

### 策展导读要点

Recovers simulatable human motion and scene geometry from monocular video. Reduces motion tracking failure rates from 55.2% to 6.9% on human-centric video benchmarks, while delivering 43% faster RL simulation throughput. Achieves over 97% success rate on benchmarks

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2512.14696) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-r2s2r-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-r2s2r-technology-map.md) 的 **31 Real2Sim from Video** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「CRISP」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **31 Real2Sim from Video**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **复现边界：** 本页作为策展清单索引节点，未独立公开可运行官方源码入口（见下方核查说明）；若官方后续发布可运行代码仓再补充入口分析。

### 源码运行时序图

**不适用**：已核对 arXiv:2512.14696 全文与清单记录，原文未提供可运行官方开源代码仓库与执行入口。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome-Real2Sim2Real](../entities/awesome-real2sim2real.md)
- 技术地图：[Awesome-Real2Sim2Real 技术地图](../overview/sun-awesome-r2s2r-technology-map.md)
- 方法/任务：[reinforcement-learning.md](../methods/reinforcement-learning.md)、[locomotion.md](../tasks/locomotion.md)

## 参考来源

- [`sources/papers/sun_awesome_r2s2r_2512_14696_crisp-contact-guided-real2sim-from-monoc.md`](../../sources/papers/sun_awesome_r2s2r_2512_14696_crisp-contact-guided-real2sim-from-monoc.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_r2s2r_catalog.md`](../../sources/papers/sun_awesome_r2s2r_catalog.md) — 列表总表
- [`sources/repos/awesome-real2sim2real.md`](../../sources/repos/awesome-real2sim2real.md)
- 论文：<https://arxiv.org/abs/2512.14696>
- [arXiv PDF](https://arxiv.org/pdf/2512.14696)：已通读方法部分（实验与附录以略读为准）：摘要、§1、§3.1–§3.4、附录 B–C

## 推荐继续阅读

- [Awesome-Real2Sim2Real 仓库](https://github.com/sun254667/Awesome-Real2Sim2Real)
- [原文](https://arxiv.org/abs/2512.14696)
