---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2027-01-02
arxiv: "2506.23135"
venue: "arXiv 2025"
summary: "A unified physics‑informed world model that jointly learns RGB video generation, temporal depth prediction, and adaptive keypoint tracking within a single framework."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/sun_awesome_wm_2506_23135_roboscape-physics-informed-embodied-worl.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
original: ../../sources/papers/sun_awesome_wm_2506_23135_roboscape-physics-informed-embodied-worl.md
authors:
  - "Yu Shang"
  - "Xin Zhang"
  - "Yinzhou Tang"
  - "Lei Jin"
  - "Chen Gao"
  - "Wei Wu"
  - "Yong Li"
---

# RoboScape

**RoboScape: Physics-informed Embodied World Model** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 044/571** 篇，分组 **114 Physics Simulation & Engine Integration**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2506.23135v1 作者元数据](https://arxiv.org/abs/2506.23135v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

A unified physics‑informed world model that jointly learns RGB video generation, temporal depth prediction, and adaptive keypoint tracking within a single framework.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- A unified physics‑informed world model that jointly learns RGB video generation, temporal depth prediction, and adaptive keypoint tracking within a single framework.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    D["AGIBOT-World 数据\nRGB / 动作 / 状态序列"] --> P["数据处理管线（Fig.1）\n深度生成 + 关键点跟踪 → 切片 → 过滤 → 难度/场景分类"]
    P --> V["视频与深度 Tokenizer\nMAGVIT-2 → s 与 z 离散 token"]
    A["机器人动作 a"] --> E["动作编码器 Ea → 动作嵌入 c"]
    V --> R["RGB 分支 F_RGB\nST-Transformer 块"]
    V --> H["深度分支 F_Depth\nST-Transformer 块"]
    E --> R
    E --> H
    H -->|"逐块特征线性投影后相加"| R
    R --> S["自回归预测下一帧 RGB token"]
    H --> Z["预测深度 token"]
    P --> K["SpatialTracker 轨迹\n按运动幅度取 top-K 关键点"]
    K --> LK["关键点时序一致性损失 + 关键点引导注意力权重"]
    S --> LK
    S --> L["联合损失 L = L_RGB + λ1 L_Depth + λ2 L_Keypoint + λ3 L_Attention"]
    Z --> L
    LK --> L
```

图依据：论文 §2.2–2.3 / Fig.1、Fig.2、式 (2)–(8)。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 044/571 |
| 分组 | 114 Physics Simulation & Engine Integration |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2506.23135> |

## 核心机制（归纳）

### 策展导读要点

A unified physics‑informed world model that jointly learns RGB video generation, temporal depth prediction, and adaptive keypoint tracking within a single framework.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2506.23135) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **114 Physics Simulation & Engine Integration** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「RoboScape」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **114 Physics Simulation & Engine Integration**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **物理信息耦合与时序深度监督**：依据 `arXiv:2506.23135`，RoboScape 在具身视频世界模型中联合监督未来 RGB 与物理知情时序深度/动态轨迹，从而减轻长时间推演中的几何漂移（清单未附带源码仓库）。

## 源码运行时序图

> 不适用：本条目为基于 `arXiv:2506.23135` 的论文实体节点，清单元数据未绑定可运行官方源码仓库，无源码入口可供绘制运行时序图。

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2506_23135_roboscape-physics-informed-embodied-worl.md`](../../sources/papers/sun_awesome_wm_2506_23135_roboscape-physics-informed-embodied-worl.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2506.23135>
- [arXiv PDF](https://arxiv.org/pdf/2506.23135)：已通读方法部分（实验与附录以略读为准）：§1 引言、§2.1–2.3 方法（含 Fig.1、Fig.2、式 1–8）、§3.1 实验设定

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2506.23135)
