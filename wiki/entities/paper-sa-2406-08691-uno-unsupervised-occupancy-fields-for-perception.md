---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-10-06
arxiv: "2406.08691"
venue: "arXiv 2024"
code: https://waabi.ai/research/uno
summary: "Unsupervised occupancy fields for perception and forecasting."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
original:
  - ../../sources/papers/sun_awesome_wm_2406_08691_uno-unsupervised-occupancy-fields-for-pe.md
sources:
  - ../../sources/papers/sun_awesome_wm_2406_08691_uno-unsupervised-occupancy-fields-for-pe.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
---

# UnO

**UnO: Unsupervised Occupancy Fields for Perception and Forecasting** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 489/571** 篇，分组 **82 Autonomous Driving**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Unsupervised occupancy fields for perception and forecasting.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Unsupervised occupancy fields for perception and forecasting.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    A["过去 H 帧 LiDAR 扫描"] --> B["体素化为 BEV 表示"]
    B --> C["LiDAR Encoder（ResNet）"]
    C --> D["BEV Feature Map Z"]
    D --> E["Implicit Occupancy Decoder（deformable attention）"]
    F["未来 LiDAR 数据"] --> G["已知传感器位姿射线投射：占据/空闲伪标签"]
    G --> H["采样 4D 查询点 q=(x,y,z,t)，N+ = N-"]
    H --> E
    E --> I["各查询点占据概率"]
    I --> J["二元交叉熵损失 L_world（自监督）"]
    G --> J
    I -.-> K["下游一：冻结 UnO + 轻量渲染网络 g_γ 预测射线深度（点云预测）"]
    I -.-> L["下游二：z 换成可学习参数 ψ，微调 BEV 语义占据预测"]
```

图依据：论文 §3（Fig. 2、Fig. 3）、§4.1、§4.2。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 489/571 |
| 分组 | 82 Autonomous Driving |
| 出处 | arXiv 2024 |
| 论文 | <https://arxiv.org/abs/2406.08691> |
| 代码/项目 | <https://waabi.ai/research/uno> |

## 核心机制（归纳）

### 策展导读要点

Unsupervised occupancy fields for perception and forecasting.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2406.08691) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **82 Autonomous Driving** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「UnO」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **82 Autonomous Driving**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **复现边界：** 本页作为策展清单索引节点，未独立公开可运行官方源码入口（见下方核查说明）；若官方后续发布可运行代码仓再补充入口分析。

### 源码运行时序图

**不适用**：公开代码入口为非 GitHub 可直接克隆源码仓（`https://waabi.ai/research/uno`），未含可静态解析的独立训练/推理项目工程树。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2406_08691_uno-unsupervised-occupancy-fields-for-pe.md`](../../sources/papers/sun_awesome_wm_2406_08691_uno-unsupervised-occupancy-fields-for-pe.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2406.08691>
- [arXiv PDF](https://arxiv.org/pdf/2406.08691)：已通读方法部分（实验与附录以略读为准）：§3（方法、架构、训练）、§4.1–4.2（下游迁移）；§5 实验设定与表格略读

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2406.08691)
