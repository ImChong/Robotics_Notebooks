---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-10-06
arxiv: "2408.14197"
venue: "arXiv 2024"
summary: "Vision-centric 4D occupancy forecasting and planning."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/sun_awesome_wm_2408_14197_drive-occworld-driving-in-the-occupancy.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
original: ../../sources/papers/sun_awesome_wm_2408_14197_drive-occworld-driving-in-the-occupancy.md
---

# Drive-OccWorld

**Drive-OccWorld: Driving in the Occupancy World – Vision-Centric 4D Occupancy Forecasting and Planning** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 415/571** 篇，分组 **82 Autonomous Driving**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Vision-centric 4D occupancy forecasting and planning.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Vision-centric 4D occupancy forecasting and planning.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    A["历史多视角相机图像"] --> B["History Encoder W_E<br/>视觉 BEV 编码器 → BEV 嵌入"]
    B --> C["Memory Queue W_M<br/>语义条件归一化 + 运动条件归一化"]
    C1["体素级语义预测 → 语义调制参数"] --> C
    C2["自车位姿变换 + 3D 后向向心流 → 运动调制参数"] --> C
    C --> D["World Decoder W_D（自回归 Transformer）<br/>BEV query：可变形自注意力 + 时间交叉注意力<br/>+ 动作条件交叉注意力 + FFN"]
    E["动作条件：速度 / 转向曲率 / 轨迹 / 高层命令<br/>Fourier 嵌入后经统一条件接口融合"] --> D
    D --> F["预测头：未来语义 occupancy + 3D 流"]
    F --> G["基于 occupancy 的规划器 P<br/>轨迹采样器给出候选轨迹"]
    G --> H["代价函数：Agent-Safety + Road-Safety + Learned-Volume<br/>选择总代价最小的轨迹"]
    H --> I["BEV Refinement：自车 query 对 BEV 嵌入交叉注意力<br/>MLP 输出最终轨迹"]
    I -->|"预测轨迹作为下一步动作条件"| E
```

图依据：论文 §Method（Fig.2 总览、Fig.3 语义条件归一化）、4D Forecasting with World Model、Action-Controllable Generation、End-to-End Planning with World Model。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 415/571 |
| 分组 | 82 Autonomous Driving |
| 出处 | arXiv 2024 |
| 论文 | <https://arxiv.org/abs/2408.14197> |

## 核心机制（归纳）

### 策展导读要点

Vision-centric 4D occupancy forecasting and planning.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2408.14197) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **82 Autonomous Driving** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Drive-OccWorld」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **82 Autonomous Driving**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **4D 占据预测与条件轨迹规划**：依据 `arXiv:2408.14197`，Drive-OccWorld 将显式动作轨迹与历史 BEV 记忆队列注入 4D 占据预测器并服务端到端规划选优；工程迁移需对齐多视角历史帧步长与语义占据网格分辨率（本清单索引未绑定公开源码）。

## 源码运行时序图

> 不适用：本条目为基于 `arXiv:2408.14197` 的论文实体节点，清单元数据未绑定可运行官方源码仓库，无源码入口可供绘制运行时序图。

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2408_14197_drive-occworld-driving-in-the-occupancy.md`](../../sources/papers/sun_awesome_wm_2408_14197_drive-occworld-driving-in-the-occupancy.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2408.14197>
- [arXiv PDF](https://arxiv.org/pdf/2408.14197)：已通读方法部分（实验与附录以略读为准）：Method 部分（问题表述、4D 预测、动作可控生成、基于 occupancy 的规划）；实验与附录略读

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2408.14197)
