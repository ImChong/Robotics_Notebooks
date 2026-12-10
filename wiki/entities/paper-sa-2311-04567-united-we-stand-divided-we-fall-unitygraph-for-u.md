---
type: entity
tags: [paper, curated-index, awesome-egocentric-vision, sun254667-ego]
status: complete
updated: 2026-12-10
arxiv: "2311.03550"
venue: "WACV 2024"
summary: "UnityGraph-based unsupervised procedure learning from unlabeled instructional videos"
original: ../../sources/papers/sun_awesome_ego_2311_04567_united-we-stand-divided-we-fall-unitygra.md
sources:
  - ../../sources/papers/sun_awesome_ego_2311_04567_united-we-stand-divided-we-fall-unitygra.md
  - ../../sources/papers/sun_awesome_ego_catalog.md
  - ../../sources/repos/awesome-egocentric-vision.md
related:
  - ../entities/awesome-egocentric-vision.md
  - ../overview/sun-awesome-ego-technology-map.md
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - ../tasks/teleoperation.md
---

# United We Stand, Divided We Fall

**United We Stand, Divided We Fall: UnityGraph for Unsupervised Procedure Learning from Videos** 收录于 [Awesome Egocentric Vision](https://github.com/sun254667/awesome-egocentric-vision) **第 134/249** 篇，分组 **292 Procedural Learning**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

UnityGraph-based unsupervised procedure learning from unlabeled instructional videos

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Ego | Egocentric Vision | 第一人称可穿戴视角感知 |
| HOI | Hand–Object Interaction | 手–物交互理解 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| VLM | Vision-Language Model | 视觉–语言模型 |

## 为什么重要

- UnityGraph-based unsupervised procedure learning from unlabeled instructional videos
- 想横向对照同一分组的其他工作，可以从 [Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    VID["同一任务的 n 段未剪辑视频"] --> CLIP["按采样率 σ / 步长 ω / 窗口 ψ 切成 clips"]
    VID -.->|"第一人称视频：滤除无手-物交互的背景帧（hand-object 检测）"| CLIP
    CLIP --> I3D["预训练 I3D ResNet-50 → clip 级 node 嵌入"]
    I3D --> UG["UnityGraph：节点 = clip 嵌入"]
    UG --> SE["跨视频边：与另一视频中余弦相似度最高的节点相连"]
    UG --> TE["视频内时间边：相邻 clip 相连"]
    SE --> N2V["Node2Vec 无监督更新嵌入（有偏随机游走）"]
    TE --> N2V
    N2V --> KM["KMeans 聚类（K 个 key-step）"]
    KM --> ORD["按簇内 clip 平均归一化时间排序 → key-step 顺序"]
```

图依据：论文 §3 / Fig.2–3（UnityGraph 与 GPL 框架）、§3.1.2（背景帧检测）、§3.2（Node2Vec、KMeans、排序）。

## 核心机制（归纳）

### 策展导读要点

UnityGraph-based unsupervised procedure learning from unlabeled instructional videos

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 134/249 |
| 分组 | 292 Procedural Learning |
| 出处 | WACV 2024 |
| 论文 | <https://arxiv.org/abs/2311.03550> |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2311.03550) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 的 **292 Procedural Learning** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「United We Stand, Divided We Fall」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **292 Procedural Learning**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 常见误区与局限

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md)
- 技术地图：[Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md)
- 方法/任务：[vla.md](../methods/vla.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_ego_2311_04567_united-we-stand-divided-we-fall-unitygra.md`](../../sources/papers/sun_awesome_ego_2311_04567_united-we-stand-divided-we-fall-unitygra.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_ego_catalog.md`](../../sources/papers/sun_awesome_ego_catalog.md) — 列表总表
- [`sources/repos/awesome-egocentric-vision.md`](../../sources/repos/awesome-egocentric-vision.md)
- 论文：<https://arxiv.org/abs/2311.03550>
- [arXiv PDF](https://arxiv.org/pdf/2311.03550)：已通读方法部分（实验与附录以略读为准）：§3 GPL 框架、§3.1 UnityGraph、§3.2 关键步骤与顺序
- 编号核对（2026-11-02）：上游清单登记的 2311.04567 经 arXiv 官方记录核对为《CellPhoneDB v5: inferring cell-cell communication from single-cell multiomics data》，与本页论文不符；已更正为 2311.03550《United We Stand, Divided We Fall: UnityGraph for Unsupervised Procedure Learning from Videos》。

## 推荐继续阅读

- [Awesome Egocentric Vision 仓库](https://github.com/sun254667/awesome-egocentric-vision)
- [原文](https://arxiv.org/abs/2311.03550)
