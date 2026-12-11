---
type: entity
tags: [paper, curated-index, awesome-egocentric-vision, sun254667-ego]
status: complete
updated: 2026-10-06
arxiv: "2605.13335"
venue: "arXiv 2026"
summary: "Turns egocentric cooking videos into executable symbolic worlds governed by graph-transition rules. Forces agents to update memory and replan without observing the true world state"
related:
  - ../entities/awesome-egocentric-vision.md
  - ../overview/sun-awesome-ego-technology-map.md
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - ../tasks/teleoperation.md
original:
  - ../../sources/papers/sun_awesome_ego_2605_13335_ego2world-compiling-egocentric-cooking-v.md
sources:
  - ../../sources/papers/sun_awesome_ego_2605_13335_ego2world-compiling-egocentric-cooking-v.md
  - ../../sources/papers/sun_awesome_ego_catalog.md
  - ../../sources/repos/awesome-egocentric-vision.md
---

# Ego2World

**Ego2World: Compiling Egocentric Cooking Videos into Executable Worlds for Belief-State Planning** 收录于 [Awesome Egocentric Vision](https://github.com/sun254667/awesome-egocentric-vision) **第 073/249** 篇，分组 **27 Embodied AI & Vision-Language-Action Ego-VLA**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Turns egocentric cooking videos into executable symbolic worlds governed by graph-transition rules. Forces agents to update memory and replan without observing the true world state

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Ego | Egocentric Vision | 第一人称可穿戴视角感知 |
| HOI | Hand–Object Interaction | 手–物交互理解 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| VLM | Vision-Language Model | 视觉–语言模型 |

## 为什么重要

- Turns egocentric cooking videos into executable symbolic worlds governed by graph-transition rules. Forces agents to update memory and replan without observing the true world state
- 想横向对照同一分组的其他工作，可以从 [Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
  A["HD-EPIC 第一视角烹饪视频标注\n（narration）"] --> B["动作分组与归一化\nprimitive actions / skills / tasks / episodes"]
  B --> QC["确定性 + LLM 辅助质检\n与任务目标对齐"]
  QC --> R["转移规则库 R\n(precondition, effect)"]
  QC --> W["隐藏可执行世界图 G^w_t\n（节点 / 边 / 属性）"]
  W --> OBS["局部观测\n参考帧 + 文本状态差异"]
  OBS --> BG["Agent 信念图 G^b_t\n由初始观测初始化"]
  BG --> LLM["LLM 规划\n输出技能序列 P"]
  LLM --> BIND["实例绑定 + 区域路由"]
  BIND --> SIM["VCSS 执行技能\n展开为 primitive actions\n匹配规则 R 并检查前置条件"]
  R --> SIM
  SIM --> W
  SIM --> FB["反馈 f_t\nSUCCESS 或 FAIL(首个违反的前置条件 c)"]
  FB --> UPD["信念更新 U(G^b_t, o_t, f_t)"]
  OBS --> UPD
  UPD --> BG
  FB -->|失败 / 信念陈旧| RP["Replan(τ, P_old, c, G^b)"]
  RP --> LLM
  W --> GOAL["成功判据：目标谓词 Φ_τ(G^w_t) = 1"]
```

图依据：论文 §3、§4.1–4.3、附录 A.1 / Fig.1、Fig.2

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 073/249 |
| 分组 | 27 Embodied AI & Vision-Language-Action Ego-VLA |
| 出处 | arXiv 2026 |
| 论文 | <https://arxiv.org/abs/2605.13335> |

## 核心机制（归纳）

### 策展导读要点

Turns egocentric cooking videos into executable symbolic worlds governed by graph-transition rules. Forces agents to update memory and replan without observing the true world state

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2605.13335) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 的 **27 Embodied AI & Vision-Language-Action Ego-VLA** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Ego2World」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **27 Embodied AI & Vision-Language-Action Ego-VLA**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **复现边界：** 本页作为策展清单索引节点，未独立公开可运行官方源码入口（见下方核查说明）；若官方后续发布可运行代码仓再补充入口分析。

### 源码运行时序图

**不适用**：该条目清单与可公开访问的论文信息均未提供可独立运行与核验的官方开源代码仓库入口。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md)
- 技术地图：[Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md)
- 方法/任务：[vla.md](../methods/vla.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_ego_2605_13335_ego2world-compiling-egocentric-cooking-v.md`](../../sources/papers/sun_awesome_ego_2605_13335_ego2world-compiling-egocentric-cooking-v.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_ego_catalog.md`](../../sources/papers/sun_awesome_ego_catalog.md) — 列表总表
- [`sources/repos/awesome-egocentric-vision.md`](../../sources/repos/awesome-egocentric-vision.md)
- 论文：<https://arxiv.org/abs/2605.13335>
- [arXiv PDF](https://arxiv.org/pdf/2605.13335)：已通读方法部分（实验与附录以略读为准）：摘要、§3、§4.1–4.3、附录 A.1 构建流程；§5 仅略读

## 推荐继续阅读

- [Awesome Egocentric Vision 仓库](https://github.com/sun254667/awesome-egocentric-vision)
- [原文](https://arxiv.org/abs/2605.13335)
