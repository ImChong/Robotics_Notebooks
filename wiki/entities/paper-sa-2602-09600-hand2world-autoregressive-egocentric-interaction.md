---
type: entity
tags: [paper, curated-index, awesome-egocentric-vision, sun254667-ego]
status: complete
updated: 2027-01-02
arxiv: "2602.09600"
venue: "arXiv 2026"
summary: "Studies egocentric interaction generation from a single scene image under free-space hand gestures. Presents Hand2World, a unified autoregressive framework addressing distribution shift, ambiguity between hand and camera"
related:
  - ../entities/awesome-egocentric-vision.md
  - ../overview/sun-awesome-ego-technology-map.md
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - ../tasks/teleoperation.md
sources:
  - ../../sources/papers/sun_awesome_ego_2602_09600_hand2world-autoregressive-egocentric-int.md
  - ../../sources/papers/sun_awesome_ego_catalog.md
  - ../../sources/repos/awesome-egocentric-vision.md
original: ../../sources/papers/sun_awesome_ego_2602_09600_hand2world-autoregressive-egocentric-int.md
authors:
  - "Yuxi Wang"
  - "Wenqi Ouyang"
  - "Tianyi Wei"
  - "Yi Dong"
  - "Zhiqi Shen"
  - "Xingang Pan"
---

# Hand2World

**Hand2World: Autoregressive Egocentric Interaction Generation via Free-Space Hand Gestures** 收录于 [Awesome Egocentric Vision](https://github.com/sun254667/awesome-egocentric-vision) **第 111/249** 篇，分组 **28 Egocentric World Models**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2602.09600v2 作者元数据](https://arxiv.org/abs/2602.09600v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

Studies egocentric interaction generation from a single scene image under free-space hand gestures. Presents Hand2World, a unified autoregressive framework addressing distribution shift, ambiguity between hand and camera motion, and arbitrary-length video generation

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Ego | Egocentric Vision | 第一人称可穿戴视角感知 |
| HOI | Hand–Object Interaction | 手–物交互理解 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| VLM | Vision-Language Model | 视觉–语言模型 |

## 为什么重要

- Studies egocentric interaction generation from a single scene image under free-space hand gestures. Presents Hand2World, a unified autoregressive framework addressing distribution shift, ambiguity between hand and camera motion, and arbitrary-length video generation
- 想横向对照同一分组的其他工作，可以从 [Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart LR
  A["参考场景图 I_scene"] --> L["Scene Latent（VAE 编码）"]
  V["单目第一视角视频（训练期）"] --> D["YOLO 手检测 + HaMeR 估计 MANO"]
  V --> C["相机轨迹估计（相对首帧归一化）"]
  D --> M["3D 手网格 → 投影渲染 S_t（轮廓 + 线框）"]
  C --> P["Plücker 射线嵌入 P_t"]
  M --> H["Hand Latent（VAE 编码）"]
  L --> CC["与 Noise Latent 通道拼接 z_in"]
  H --> CC
  CC --> T["Wan2.1-1.3B-Control 流匹配视频 DiT"]
  P --> AD["Camera Adapter"]
  AD -->|"逐元素相加到 patch 嵌入"| T
  T --> TE["双向扩散 Teacher（Hand2World）"]
  TE --> DIST["蒸馏：ODE 预训练 + DMD + Self-Forcing"]
  DIST --> ST["因果自回归 Student（Hand2World-AR）"]
  ST --> OUT["分块 KV 缓存推理，任意长度视频"]
```

图依据：论文 §3.1、§3.3–§3.7 / Fig. 2（训练期标注管线为 §3.5，推理时手势与相机输入的获取方式按图 2 理解）。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 111/249 |
| 分组 | 28 Egocentric World Models |
| 出处 | arXiv 2026 |
| 论文 | <https://arxiv.org/abs/2602.09600> |

## 核心机制（归纳）

### 策展导读要点

Studies egocentric interaction generation from a single scene image under free-space hand gestures. Presents Hand2World, a unified autoregressive framework addressing distribution shift, ambiguity between hand and camera motion, and arbitrary-length video generation

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2602.09600) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 的 **28 Egocentric World Models** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Hand2World」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **28 Egocentric World Models**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **自由空间手势条件替代脆弱掩码控制**：依据 `arXiv:2602.09600`，Hand2World 针对第一视角手部掩码在遮挡/自由空间移动中的分布偏移脆弱性，以三维交互表征驱动自回归手—环境交互视频生成，工程部署须对齐头显与三维手势参数化（清单未绑定源码仓）。

## 源码运行时序图

> 不适用：本条目为基于 `arXiv:2602.09600` 的论文实体节点，清单元数据未绑定可运行官方源码仓库，无源码入口可供绘制运行时序图。

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md)
- 技术地图：[Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md)
- 方法/任务：[vla.md](../methods/vla.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_ego_2602_09600_hand2world-autoregressive-egocentric-int.md`](../../sources/papers/sun_awesome_ego_2602_09600_hand2world-autoregressive-egocentric-int.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_ego_catalog.md`](../../sources/papers/sun_awesome_ego_catalog.md) — 列表总表
- [`sources/repos/awesome-egocentric-vision.md`](../../sources/repos/awesome-egocentric-vision.md)
- 论文：<https://arxiv.org/abs/2602.09600>
- [arXiv PDF](https://arxiv.org/pdf/2602.09600)：已通读方法部分（实验与附录以略读为准）：§1 引言、§3 方法（3.1–3.7）、§4.1 实验设定

## 推荐继续阅读

- [Awesome Egocentric Vision 仓库](https://github.com/sun254667/awesome-egocentric-vision)
- [原文](https://arxiv.org/abs/2602.09600)
