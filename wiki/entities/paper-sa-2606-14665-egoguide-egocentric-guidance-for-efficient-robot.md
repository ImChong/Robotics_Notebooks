---
type: entity
tags: [paper, curated-index, awesome-egocentric-vision, sun254667-ego]
status: complete
updated: 2026-10-06
arxiv: "2606.14665"
venue: "arXiv 2026"
summary: "A collection interface recording synchronized wrist and head/egocentric observations with online visual-geometric data quality guidance. Introduces a Gated Egocentric Residual Policy for robust learning"
related:
  - ../entities/awesome-egocentric-vision.md
  - ../overview/sun-awesome-ego-technology-map.md
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - ../tasks/teleoperation.md
original:
  - ../../sources/papers/sun_awesome_ego_2606_14665_egoguide-egocentric-guidance-for-efficie.md
sources:
  - ../../sources/papers/sun_awesome_ego_2606_14665_egoguide-egocentric-guidance-for-efficie.md
  - ../../sources/papers/sun_awesome_ego_catalog.md
  - ../../sources/repos/awesome-egocentric-vision.md
---

# EgoGuide

**EgoGuide: Egocentric Guidance for Efficient Robot-Free Demonstration Collection and Learning** 收录于 [Awesome Egocentric Vision](https://github.com/sun254667/awesome-egocentric-vision) **第 079/249** 篇，分组 **27 Embodied AI & Vision-Language-Action Ego-VLA**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

A collection interface recording synchronized wrist and head/egocentric observations with online visual-geometric data quality guidance. Introduces a Gated Egocentric Residual Policy for robust learning

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Ego | Egocentric Vision | 第一人称可穿戴视角感知 |
| HOI | Hand–Object Interaction | 手–物交互理解 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| VLM | Vision-Language Model | 视觉–语言模型 |

## 为什么重要

- A collection interface recording synchronized wrist and head/egocentric observations with online visual-geometric data quality guidance. Introduces a Gated Egocentric Residual Policy for robust learning
- 想横向对照同一分组的其他工作，可以从 [Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    subgraph HW["EgoGuide-UMI 硬件（基于 exUMI）"]
        W["手持夹爪：腕部鱼眼相机 I_W + 夹爪宽度 g（20 Hz）"]
        Q["Meta Quest 头显：头部图像 I_H、头部位姿 T_H、腕部位姿 T_W（72 Hz）"]
        W --> S["UDP 同步，打包观测 o 发往工作站"]
        Q --> S
    end
    S --> C["在线覆盖度引导（2 Hz）：DINOv2 / CLIP 特征近邻相似度 + 腕部位姿相似度，转为新颖度百分位"]
    C --> AR["AR 界面显示三项 0-100 新颖度，演示者调整初始状态后录制"]
    AR --> E["录制 episode（支持从任务中途开始的 partial demonstration）"]
    E --> F["静态过滤：缺模态 / 过短 / 位姿跳变 / 模糊或亮度异常则拒收"]
    F --> M["合格 episode 降采样后入特征记忆库"]
    M -.-> C
    F --> D["演示数据集"]
    D --> B["阶段1 腕部基础策略：A_b = π_b(I_W, T_W, ℓ)，flow-matching 训练后冻结"]
    D --> R["阶段2 egocentric 残差专家：(A_r, α) = π_r(I_H, T_H←W, ℓ)"]
    B --> G["门控融合：Â = (1-α)·A_b + α·A_r"]
    R --> G
```

图依据：论文 §3.1 / §3.2 / §4 / Fig.1-3

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 079/249 |
| 分组 | 27 Embodied AI & Vision-Language-Action Ego-VLA |
| 出处 | arXiv 2026 |
| 论文 | <https://arxiv.org/abs/2606.14665> |

## 核心机制（归纳）

### 策展导读要点

A collection interface recording synchronized wrist and head/egocentric observations with online visual-geometric data quality guidance. Introduces a Gated Egocentric Residual Policy for robust learning

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2606.14665) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 的 **27 Embodied AI & Vision-Language-Action Ego-VLA** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「EgoGuide」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **27 Embodied AI & Vision-Language-Action Ego-VLA**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **复现边界：** 本页作为策展清单索引节点，未独立公开可运行官方源码入口（见下方核查说明）；若官方后续发布可运行代码仓再补充入口分析。

### 源码运行时序图

**不适用**：已核对 arXiv:2606.14665 全文与清单记录，原文未提供可运行官方开源代码仓库与执行入口。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md)
- 技术地图：[Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md)
- 方法/任务：[vla.md](../methods/vla.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_ego_2606_14665_egoguide-egocentric-guidance-for-efficie.md`](../../sources/papers/sun_awesome_ego_2606_14665_egoguide-egocentric-guidance-for-efficie.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_ego_catalog.md`](../../sources/papers/sun_awesome_ego_catalog.md) — 列表总表
- [`sources/repos/awesome-egocentric-vision.md`](../../sources/repos/awesome-egocentric-vision.md)
- 论文：<https://arxiv.org/abs/2606.14665>
- [arXiv PDF](https://arxiv.org/pdf/2606.14665)：已通读方法部分（实验与附录以略读为准）：§3 EgoGuide System、§4 Algorithm、§5.3 与 §6 结论

## 推荐继续阅读

- [Awesome Egocentric Vision 仓库](https://github.com/sun254667/awesome-egocentric-vision)
- [原文](https://arxiv.org/abs/2606.14665)
