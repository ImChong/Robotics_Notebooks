---
type: entity
tags: [paper, curated-index, awesome-real2sim2real, sun254667-r2s2r]
status: complete
updated: 2026-10-06
arxiv: "2509.06798"
venue: "arXiv 2025"
summary: "A scalable real2sim2real system that leverages 3D generation to automate asset mining, generation, and rare-case data synthesis"
related:
  - ../entities/awesome-real2sim2real.md
  - ../overview/sun-awesome-r2s2r-technology-map.md
  - ../methods/reinforcement-learning.md
  - ../methods/crisp-real2sim.md
  - ../tasks/locomotion.md
  - ../tasks/manipulation.md
original:
  - ../../sources/papers/sun_awesome_r2s2r_2509_06798_synthdrive-scalable-real2sim2real-sensor.md
sources:
  - ../../sources/papers/sun_awesome_r2s2r_2509_06798_synthdrive-scalable-real2sim2real-sensor.md
  - ../../sources/papers/sun_awesome_r2s2r_catalog.md
  - ../../sources/repos/awesome-real2sim2real.md
---

# SynthDrive

**SynthDrive: Scalable Real2Sim2Real Sensor Simulation Pipeline for High-Fidelity Asset Generation and Driving Data Synthesis** 收录于 [Awesome-Real2Sim2Real](https://github.com/sun254667/Awesome-Real2Sim2Real) **第 049/063** 篇，分组 **42 Simulation Frameworks & Pipelines**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

A scalable real2sim2real system that leverages 3D generation to automate asset mining, generation, and rare-case data synthesis

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 仿真策略迁移到真机 |
| Real2Sim | Real to Simulation | 真机数据重建/校准仿真 |
| R2S2R | Real2Sim2Real | 真机→仿真→真机闭环 |
| DR | Domain Randomization | 域随机化 |

## 为什么重要

- A scalable real2sim2real system that leverages 3D generation to automate asset mining, generation, and rare-case data synthesis
- 想横向对照同一分组的其他工作，可以从 [Awesome-Real2Sim2Real 技术地图](../overview/sun-awesome-r2s2r-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome-Real2Sim2Real](../entities/awesome-real2sim2real.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    A["文本提示<br/>如 portable traffic lights、irregular obstacles"] --> B["图像挖掘: 已有驾驶数据的 CLIP 文本-图像检索<br/>+ 网络搜索引擎补充"]
    B --> C["单视角输入图像"]
    C --> D["Zero123++ 生成多视角图像"]
    D --> E["InstantMesh (LRM) 初始化粗网格"]
    D --> F["StableNormal 预测多视角法线图"]
    E --> G["迭代网格优化<br/>可微渲染 + 法线/掩码/拉普拉斯损失 + 表面重网格化"]
    F --> G
    G --> H["精细网格"]
    D --> I["扩散式超分 2 倍放大多视角图像"]
    I --> J["显式纹理融合: 最大余弦视角取色, 接缝平滑, 补全不可见顶点"]
    H --> J
    J --> K["带纹理 3D 资产"]
    L["道路重建(LiDAR 聚合 / 多视角立体)与目标跟踪"] --> M["在无碰撞区域放置资产"]
    K --> M
    M --> N["HDR 环境光 + 光线投射渲染前景 + 遮挡掩码"]
    N --> O["alpha 混合合成 + 视频协调器(harmonizer)调色"]
    O --> P["稀有场景驾驶数据"]
```

图依据：论文 §III（A 图像挖掘、B 3D 资产生成、C 场景合成）/ Fig. 2、Fig. 3。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 049/063 |
| 分组 | 42 Simulation Frameworks & Pipelines |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2509.06798> |

## 核心机制（归纳）

### 策展导读要点

A scalable real2sim2real system that leverages 3D generation to automate asset mining, generation, and rare-case data synthesis

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2509.06798) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-r2s2r-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-r2s2r-technology-map.md) 的 **42 Simulation Frameworks & Pipelines** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「SynthDrive」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **42 Simulation Frameworks & Pipelines**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **复现边界：** 本页作为策展清单索引节点，未独立公开可运行官方源码入口（见下方核查说明）；若官方后续发布可运行代码仓再补充入口分析。

### 源码运行时序图

**不适用**：已核对 arXiv:2509.06798 全文与清单记录，原文未提供可运行官方开源代码仓库与执行入口。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome-Real2Sim2Real](../entities/awesome-real2sim2real.md)
- 技术地图：[Awesome-Real2Sim2Real 技术地图](../overview/sun-awesome-r2s2r-technology-map.md)
- 方法/任务：[reinforcement-learning.md](../methods/reinforcement-learning.md)、[locomotion.md](../tasks/locomotion.md)

## 参考来源

- [`sources/papers/sun_awesome_r2s2r_2509_06798_synthdrive-scalable-real2sim2real-sensor.md`](../../sources/papers/sun_awesome_r2s2r_2509_06798_synthdrive-scalable-real2sim2real-sensor.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_r2s2r_catalog.md`](../../sources/papers/sun_awesome_r2s2r_catalog.md) — 列表总表
- [`sources/repos/awesome-real2sim2real.md`](../../sources/repos/awesome-real2sim2real.md)
- 论文：<https://arxiv.org/abs/2509.06798>
- [arXiv PDF](https://arxiv.org/pdf/2509.06798)：已通读方法部分（实验与附录以略读为准）：§III（A 图像挖掘、B 3D 资产生成、C 场景合成）；§IV 实验略读

## 推荐继续阅读

- [Awesome-Real2Sim2Real 仓库](https://github.com/sun254667/Awesome-Real2Sim2Real)
- [原文](https://arxiv.org/abs/2509.06798)
