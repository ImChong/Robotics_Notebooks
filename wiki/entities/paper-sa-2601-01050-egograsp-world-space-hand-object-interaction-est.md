---
type: entity
tags: [paper, curated-index, awesome-egocentric-vision, sun254667-ego]
status: complete
updated: 2026-10-06
arxiv: "2601.01050"
venue: "arXiv 2026"
summary: "The first method to reconstruct world-space hand-object interactions (W-HOI) from dynamic egoview videos, supporting open-vocabulary objects"
related:
  - ../entities/awesome-egocentric-vision.md
  - ../overview/sun-awesome-ego-technology-map.md
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - ../tasks/teleoperation.md
original:
  - ../../sources/papers/sun_awesome_ego_2601_01050_egograsp-world-space-hand-object-interac.md
sources:
  - ../../sources/papers/sun_awesome_ego_2601_01050_egograsp-world-space-hand-object-interac.md
  - ../../sources/papers/sun_awesome_ego_catalog.md
  - ../../sources/repos/awesome-egocentric-vision.md
---

# EgoGrasp

**EgoGrasp: World-Space Hand-Object Interaction Estimation from Egocentric Videos** 收录于 [Awesome Egocentric Vision](https://github.com/sun254667/awesome-egocentric-vision) **第 014/249** 篇，分组 **22 Hand-Object Interaction & Fine-grained Activity**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

The first method to reconstruct world-space hand-object interactions (W-HOI) from dynamic egoview videos, supporting open-vocabulary objects

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Ego | Egocentric Vision | 第一人称可穿戴视角感知 |
| HOI | Hand–Object Interaction | 手–物交互理解 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| VLM | Vision-Language Model | 视觉–语言模型 |

## 为什么重要

- The first method to reconstruct world-space hand-object interactions (W-HOI) from dynamic egoview videos, supporting open-vocabulary objects
- 想横向对照同一分组的其他工作，可以从 [Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    VID["egocentric 单目动态相机视频 V"] --> PRE
    subgraph PRE["阶段一：预处理（现成基础模型）"]
        direction TB
        DA3["Depth-Anything3：相机内外参 + 深度图，建立世界坐标系"]
        WIL["WiLoR：MANO 手部参数；以 MANO 深度对齐度量尺度"]
        OBJ["SAM3D（多视角实现）得网格与初始位姿 → MEMFOF 光流 + PnP 跟踪 6DoF → SAM2 掩码 IoU 过滤不可靠帧"]
    end
    PRE --> BD
    subgraph BD["阶段二：Body Diffusion"]
        direction TB
        CPF["CPF 帧间变换条件编码"] --> W["Body Diffusion W：生成 SMPL-X 上半身姿态"]
        W --> TTO1["测试时优化：姿态锚定 / 手部姿态 / 2D 关键点 / 腕部损失"]
    end
    BD --> HD
    subgraph HD["阶段三：HOI Diffusion"]
        direction TB
        COND["条件：腕坐标系下可靠 6DoF、粗平移、抓取标签、手部姿态与关节"] --> H["HOI Diffusion H：补全离散 6DoF 为连续轨迹"]
        H --> TTO2["测试时优化：物体锚定 / 接触 / 穿透 / 时间平滑"]
    end
    HD --> OUT["世界坐标系下手部 + 物体 6DoF 的 W-HOI 重建"]
```

图依据：论文 §1、§3.1–3.4（Fig.2 三阶段总览、Fig.3 物体 6DoF 估计）

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 014/249 |
| 分组 | 22 Hand-Object Interaction & Fine-grained Activity |
| 出处 | arXiv 2026 |
| 论文 | <https://arxiv.org/abs/2601.01050> |

## 核心机制（归纳）

### 策展导读要点

The first method to reconstruct world-space hand-object interactions (W-HOI) from dynamic egoview videos, supporting open-vocabulary objects

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2601.01050) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 的 **22 Hand-Object Interaction & Fine-grained Activity** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「EgoGrasp」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **22 Hand-Object Interaction & Fine-grained Activity**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **复现边界：** 本页作为策展清单索引节点，未独立公开可运行官方源码入口（见下方核查说明）；若官方后续发布可运行代码仓再补充入口分析。

### 源码运行时序图

**不适用**：已核对 arXiv:2601.01050 全文与清单记录，原文未提供可运行官方开源代码仓库与执行入口。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md)
- 技术地图：[Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md)
- 方法/任务：[vla.md](../methods/vla.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_ego_2601_01050_egograsp-world-space-hand-object-interac.md`](../../sources/papers/sun_awesome_ego_2601_01050_egograsp-world-space-hand-object-interac.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_ego_catalog.md`](../../sources/papers/sun_awesome_ego_catalog.md) — 列表总表
- [`sources/repos/awesome-egocentric-vision.md`](../../sources/repos/awesome-egocentric-vision.md)
- 论文：<https://arxiv.org/abs/2601.01050>
- [arXiv PDF](https://arxiv.org/pdf/2601.01050)：已通读方法部分（实验与附录以略读为准）：§1–§3（预处理、Body Diffusion、HOI Diffusion 与测试时优化）与 §4.1 实现细节；§4 其余实验与附录略读

## 推荐继续阅读

- [Awesome Egocentric Vision 仓库](https://github.com/sun254667/awesome-egocentric-vision)
- [原文](https://arxiv.org/abs/2601.01050)
