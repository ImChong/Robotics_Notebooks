---
type: entity
tags: [paper, curated-index, awesome-egocentric-vision, sun254667-ego]
status: complete
updated: 2026-10-06
arxiv: "2606.15417"
venue: "arXiv 2026"
summary: "Proposes converting videos into Temporal Action Graphs with a multi-stage prompting pipeline, enabling efficient in-context few-shot learning across 11 open-weight VLMs from 2B to 235B parameters"
related:
  - ../entities/awesome-egocentric-vision.md
  - ../overview/sun-awesome-ego-technology-map.md
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - ../tasks/teleoperation.md
original:
  - ../../sources/papers/sun_awesome_ego_2606_15417_from-frames-to-temporal-graphs-in-contex.md
sources:
  - ../../sources/papers/sun_awesome_ego_2606_15417_from-frames-to-temporal-graphs-in-contex.md
  - ../../sources/papers/sun_awesome_ego_catalog.md
  - ../../sources/repos/awesome-egocentric-vision.md
---

# From Frames to Temporal Graphs

**From Frames to Temporal Graphs: In-Context Egocentric Action Recognition with Vision-Language Models** 收录于 [Awesome Egocentric Vision](https://github.com/sun254667/awesome-egocentric-vision) **第 167/249** 篇，分组 **Action Recognition & Detection**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Proposes converting videos into Temporal Action Graphs with a multi-stage prompting pipeline, enabling efficient in-context few-shot learning across 11 open-weight VLMs from 2B to 235B parameters

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Ego | Egocentric Vision | 第一人称可穿戴视角感知 |
| HOI | Hand–Object Interaction | 手–物交互理解 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| VLM | Vision-Language Model | 视觉–语言模型 |

## 为什么重要

- Proposes converting videos into Temporal Action Graphs with a multi-stage prompting pipeline, enabling efficient in-context few-shot learning across 11 open-weight VLMs from 2B to 235B parameters
- 想横向对照同一分组的其他工作，可以从 [Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    V["egocentric 视频<br/>均匀采样 M 帧 (如 16)"] --> W["去掉首尾帧，取内部帧<br/>重叠滑动窗口 W_t (最大 n=4，步长 1)"]
    W --> S1["Stage I 语义描述<br/>VLM 对每个窗口生成自然语言叙述 N_t<br/>(锚定窗口末帧的主导交互)"]
    S1 --> S2["Stage II 符号抽取<br/>VLM 仅读 N_t，输出 JSON 局部图 G_t<br/>三元组 (source, relation, object)"]
    S2 --> G["按时间索引拼接局部图<br/>Temporal Action Graph G^τ"]
    G --> SER["确定性序列化<br/>时间序三元组文本"]
    SER --> P["VLM 在封闭动作集上预测<br/>返回前 5 个动作与置信度"]
    EX["可选：每类 k 个带标签图示例<br/>(in-context learning)"] -.-> P
```

图依据：论文 §3 / Fig.2（§3.1 时间分解、§3.2 神经符号映射、§3.3 TAG 构建、§3.4 动作预测与 ICL）

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 167/249 |
| 分组 | Action Recognition & Detection |
| 出处 | arXiv 2026 |
| 论文 | <https://arxiv.org/abs/2606.15417> |

## 核心机制（归纳）

### 策展导读要点

Proposes converting videos into Temporal Action Graphs with a multi-stage prompting pipeline, enabling efficient in-context few-shot learning across 11 open-weight VLMs from 2B to 235B parameters

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2606.15417) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 的 **Action Recognition & Detection** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「From Frames to Temporal Graphs」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Action Recognition & Detection**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **复现边界：** 本页作为策展清单索引节点，未独立公开可运行官方源码入口（见下方核查说明）；若官方后续发布可运行代码仓再补充入口分析。

### 源码运行时序图

**不适用**：已核对 arXiv:2606.15417 全文与清单记录，原文未提供可运行官方开源代码仓库与执行入口。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md)
- 技术地图：[Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md)
- 方法/任务：[vla.md](../methods/vla.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_ego_2606_15417_from-frames-to-temporal-graphs-in-contex.md`](../../sources/papers/sun_awesome_ego_2606_15417_from-frames-to-temporal-graphs-in-contex.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_ego_catalog.md`](../../sources/papers/sun_awesome_ego_catalog.md) — 列表总表
- [`sources/repos/awesome-egocentric-vision.md`](../../sources/repos/awesome-egocentric-vision.md)
- 论文：<https://arxiv.org/abs/2606.15417>
- [arXiv PDF](https://arxiv.org/pdf/2606.15417)：已通读方法部分（实验与附录以略读为准）：§3 方法（时间分解、两阶段提示、TAG 构建、预测与 ICL）、§4 的推理设置；实验结果与附录略读

## 推荐继续阅读

- [Awesome Egocentric Vision 仓库](https://github.com/sun254667/awesome-egocentric-vision)
- [原文](https://arxiv.org/abs/2606.15417)
