---
type: entity
tags: [paper, curated-index, awesome-egocentric-vision, sun254667-ego]
status: complete
updated: 2026-10-06
arxiv: "2605.01666"
venue: "arXiv 2026"
summary: "A mixed-initiative framework for annotating egocentric procedural video by constructing structured event graphs for Human-Object Interactions, motivated by learning robot manipulation from human demonstration"
related:
  - ../entities/awesome-egocentric-vision.md
  - ../overview/sun-awesome-ego-technology-map.md
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - ../tasks/teleoperation.md
original:
  - ../../sources/papers/sun_awesome_ego_2605_01666_impact-hoi-supervisory-control-for-onset.md
sources:
  - ../../sources/papers/sun_awesome_ego_2605_01666_impact-hoi-supervisory-control-for-onset.md
  - ../../sources/papers/sun_awesome_ego_catalog.md
  - ../../sources/repos/awesome-egocentric-vision.md
---

# IMPACT-HOI

**IMPACT-HOI: Supervisory Control for Onset-Anchored Partial HOI Event Construction** 收录于 [Awesome Egocentric Vision](https://github.com/sun254667/awesome-egocentric-vision) **第 024/249** 篇，分组 **22 Hand-Object Interaction & Fine-grained Activity**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

A mixed-initiative framework for annotating egocentric procedural video by constructing structured event graphs for Human-Object Interactions, motivated by learning robot manipulation from human demonstration

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Ego | Egocentric Vision | 第一人称可穿戴视角感知 |
| HOI | Hand–Object Interaction | 手–物交互理解 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| VLM | Vision-Language Model | 视觉–语言模型 |

## 为什么重要

- A mixed-initiative framework for annotating egocentric procedural video by constructing structured event graphs for Human-Object Interactions, motivated by learning robot manipulation from human demonstration
- 想横向对照同一分组的其他工作，可以从 [Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    IN["输入：第一人称视频片段 + 单手流的部分事件状态<br/>(onset、verb、noun 存在性、noun；各字段状态 空/建议/已确认)"] --> HOP["HOP 手部引导的 onset 先验<br/>由手部轨迹生成候选并打分，选出 onset 与 onset band<br/>证据不足时弃权，退回时间线引导"]
    HOP --> FEAT["事件局部特征：部分状态 + verb/noun 线索 + 冻结视频骨干的全局与 onset 局部特征"]
    FEAT --> AD["轻量语义 adapter<br/>联合输出 onset / verb / noun 存在性 / noun 的分数"]
    AD --> SCR["SCR 统计引导协同精修<br/>用历史统计（先验、共现、无 noun 倾向）确定性重加权<br/>依赖顺序：noun 存在性 → noun → verb → onset"]
    SCR --> RD["特征回注并二次解码<br/>二次结果仅在联合得分提升时采纳"]
    LOCK["人工锁定字段：clamp 到已确认值 + 本体合法性约束"] --> DEC["Lock 约束解码得到事件假设"]
    RD --> DEC
    DEC --> TSC["TSC 信任校准监督控制器<br/>候选干预按 效用 + 增益 − 代价 − 覆盖风险 排序<br/>剔除违反锁或超出权限者"]
    TSC --> Q["直接询问人工"]
    TSC --> C["给出建议待人工确认"]
    TSC --> A["保守的局部自动补全"]
    Q --> H["标注员响应：接受/编辑 → 字段变为已确认"]
    C --> H
    A --> H
    H -->|"更新事件状态，记录交互日志用于重新校准"| IN
```

图依据：论文 §III（A 问题设定、B HOP、C 事件局部补全含 SCR 与特征回注、D 人工锁 clamp-and-re-decode、E TSC、F 人机监督闭环）/ Fig. 1。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 024/249 |
| 分组 | 22 Hand-Object Interaction & Fine-grained Activity |
| 出处 | arXiv 2026 |
| 论文 | <https://arxiv.org/abs/2605.01666> |

## 核心机制（归纳）

### 策展导读要点

A mixed-initiative framework for annotating egocentric procedural video by constructing structured event graphs for Human-Object Interactions, motivated by learning robot manipulation from human demonstration

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2605.01666) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 的 **22 Hand-Object Interaction & Fine-grained Activity** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「IMPACT-HOI」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **22 Hand-Object Interaction & Fine-grained Activity**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **复现边界：** 本页作为策展清单索引节点，未独立公开可运行官方源码入口（见下方核查说明）；若官方后续发布可运行代码仓再补充入口分析。

### 源码运行时序图

**不适用**：已核对 arXiv:2605.01666 全文与清单记录，原文未提供可运行官方开源代码仓库与执行入口。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md)
- 技术地图：[Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md)
- 方法/任务：[vla.md](../methods/vla.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_ego_2605_01666_impact-hoi-supervisory-control-for-onset.md`](../../sources/papers/sun_awesome_ego_2605_01666_impact-hoi-supervisory-control-for-onset.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_ego_catalog.md`](../../sources/papers/sun_awesome_ego_catalog.md) — 列表总表
- [`sources/repos/awesome-egocentric-vision.md`](../../sources/repos/awesome-egocentric-vision.md)
- 论文：<https://arxiv.org/abs/2605.01666>
- [arXiv PDF](https://arxiv.org/pdf/2605.01666)：已通读方法部分（实验与附录以略读为准）：摘要、§I 引言、§II 相关工作、§III 方法（A–F）、§IV 用户研究协议与主结果

## 推荐继续阅读

- [Awesome Egocentric Vision 仓库](https://github.com/sun254667/awesome-egocentric-vision)
- [原文](https://arxiv.org/abs/2605.01666)
