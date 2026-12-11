---
type: entity
tags: [paper, curated-index, awesome-real2sim2real, sun254667-r2s2r]
status: complete
updated: 2026-10-06
arxiv: "2503.00370"
venue: "arXiv 2025"
summary: "Simulating object dynamics from real-world perception shows great promise for digital twins and robotic manipulation but demands labor-intensive measurements"
related:
  - ../entities/awesome-real2sim2real.md
  - ../overview/sun-awesome-r2s2r-technology-map.md
  - ../methods/reinforcement-learning.md
  - ../methods/crisp-real2sim.md
  - ../tasks/locomotion.md
  - ../tasks/manipulation.md
original:
  - ../../sources/papers/sun_awesome_r2s2r_2503_00370_scalable-real2sim-physics-aware-asset-ge.md
sources:
  - ../../sources/papers/sun_awesome_r2s2r_2503_00370_scalable-real2sim-physics-aware-asset-ge.md
  - ../../sources/papers/sun_awesome_r2s2r_catalog.md
  - ../../sources/repos/awesome-real2sim2real.md
---

# Scalable Real2Sim

**Scalable Real2Sim: Physics-Aware Asset Generation Via Robotic Pick-and-Place Setups** 收录于 [Awesome-Real2Sim2Real](https://github.com/sun254667/Awesome-Real2Sim2Real) **第 034/063** 篇，分组 **32 Real2Sim for Manipulation & Interaction**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Simulating object dynamics from real-world perception shows great promise for digital twins and robotic manipulation but demands labor-intensive measurements

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 仿真策略迁移到真机 |
| Real2Sim | Real to Simulation | 真机数据重建/校准仿真 |
| R2S2R | Real2Sim2Real | 真机→仿真→真机闭环 |
| DR | Domain Randomization | 域随机化 |

## 为什么重要

- Simulating object dynamics from real-world perception shows great promise for digital twins and robotic manipulation but demands labor-intensive measurements
- 想横向对照同一分组的其他工作，可以从 [Awesome-Real2Sim2Real 技术地图](../overview/sun-awesome-r2s2r-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome-Real2Sim2Real](../entities/awesome-real2sim2real.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    B1["Bin 1：机器人抓取物体"] --> SCAN["在固定 RGBD 相机前沿两条垂直轴旋转，并重抓取以减少遮挡"]
    SCAN --> SEG["SAM2 视频分割：物体掩码 + 夹爪掩码；物体跟踪得到位姿"]
    SEG --> REC["物体中心重建（NeRF、Gaussian Splatting 等）：alpha-transparent training，忽略夹爪掩码内像素"]
    REC --> V["视觉几何 V：带纹理三角网格"]
    V --> CD["近似凸分解 + 凸包"]
    CD --> C["碰撞几何 C"]
    B1 --> EXC["激励轨迹：有限傅里叶级数参数化，自定义增广拉格朗日 + 黑盒优化"]
    EXC --> ID1["一次性机器人参数辨识（半定规划，物理可行性约束）"]
    ID1 --> ID2["抓取物体后重新辨识末端连杆，两次参数之差得到物体参数"]
    ID2 --> P["物理属性 P：质量、质心、转动惯量"]
    V --> OUT["可仿真资产：V + C + P"]
    C --> OUT
    P --> OUT
    P --> B2["放入 Bin 2，处理下一物体"]
```

图依据：论文 Fig. 1 与 §III-A 至 §III-D（视觉几何、碰撞几何、物理参数辨识）。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 034/063 |
| 分组 | 32 Real2Sim for Manipulation & Interaction |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2503.00370> |

## 核心机制（归纳）

### 策展导读要点

Simulating object dynamics from real-world perception shows great promise for digital twins and robotic manipulation but demands labor-intensive measurements

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2503.00370) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-r2s2r-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-r2s2r-technology-map.md) 的 **32 Real2Sim for Manipulation & Interaction** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Scalable Real2Sim」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **32 Real2Sim for Manipulation & Interaction**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **复现边界：** 本页作为策展清单索引节点，未独立公开可运行官方源码入口（见下方核查说明）；若官方后续发布可运行代码仓再补充入口分析。

### 源码运行时序图

**不适用**：已核对 arXiv:2503.00370 全文与清单记录，原文未提供可运行官方开源代码仓库与执行入口。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome-Real2Sim2Real](../entities/awesome-real2sim2real.md)
- 技术地图：[Awesome-Real2Sim2Real 技术地图](../overview/sun-awesome-r2s2r-technology-map.md)
- 方法/任务：[reinforcement-learning.md](../methods/reinforcement-learning.md)、[locomotion.md](../tasks/locomotion.md)

## 参考来源

- [`sources/papers/sun_awesome_r2s2r_2503_00370_scalable-real2sim-physics-aware-asset-ge.md`](../../sources/papers/sun_awesome_r2s2r_2503_00370_scalable-real2sim-physics-aware-asset-ge.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_r2s2r_catalog.md`](../../sources/papers/sun_awesome_r2s2r_catalog.md) — 列表总表
- [`sources/repos/awesome-real2sim2real.md`](../../sources/repos/awesome-real2sim2real.md)
- 论文：<https://arxiv.org/abs/2503.00370>
- [arXiv PDF](https://arxiv.org/pdf/2503.00370)：已通读方法部分（实验与附录以略读为准）：§I 引言、§III-A 至 §III-D（含 Fig. 1/2/3）；实验部分以略读为准

## 推荐继续阅读

- [Awesome-Real2Sim2Real 仓库](https://github.com/sun254667/Awesome-Real2Sim2Real)
- [原文](https://arxiv.org/abs/2503.00370)
