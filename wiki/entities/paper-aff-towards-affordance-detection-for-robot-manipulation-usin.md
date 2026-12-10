---
type: entity
tags: [paper, curated-index, awesome-affordance-learning, affordance-learning, embodied-ai]
status: complete
updated: 2026-12-10
project_id: aff-towards-affordance-detection-for-robot-manipulation-usin
url: "https://link.springer.com/article/10.1007/s10514-018-9787-5"
venue: "Autonomous Robots 2019"
summary: "Autonomous Robots 2019 的 affordance 论文，清单分组：Perception（Scope: Object；Perception Subcategory: Visual）。"
related:
  - ../entities/paper-affordance-learning-embodied-ai-survey.md
  - ../overview/affordance-awesome-technology-map.md
  - ../tasks/manipulation.md
  - ../methods/vla.md
sources:
  - ../../sources/papers/affordance_awesome_towards-affordance-detection-for-robot-manipulation-usin.md
  - ../../sources/papers/affordance_awesome_catalog.md
  - ../../sources/repos/awesome-affordance-learning.md
original: ../../sources/papers/affordance_awesome_towards-affordance-detection-for-robot-manipulation-usin.md
---

# Towards Affordance Detection for Robot Manipulation Using Affordance for Part...

**Towards Affordance Detection for Robot Manipulation Using Affordance for Parts and Parts for Affordance**（Autonomous Robots 2019）收录于 [Awesome-Affordance-Learning](https://github.com/hq-King/Awesome-Affordance-Learning)，属于具身 AI affordance 学习综述的配套论文清单。本页是 **清单索引**：给出它在综述分类里的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Towards Affordance Detection for Robot Manipulation Using Affordance for Parts and Parts for Affordance——在清单中归入 **Perception（Scope: Object；Perception Subcategory: Visual）**（清单未附方法摘要，此处不替原文概括贡献）。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Affordance | Action possibility (Gibson) | 环境/物体对 agent 提供的可交互机会 |
| HOI | Human-Object Interaction | 人–物交互，常作 affordance 监督来源 |
| VLM | Vision-Language Model | 视觉–语言模型，用于 affordance 推理与接地 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |

## 为什么重要

- 综述把 affordance 学习拆成感知、推理、引导动作三段（见 [综述实体页](../entities/paper-affordance-learning-embodied-ai-survey.md)），本条目是其中一段的代表文献之一。
- 可顺着 [技术地图](../overview/affordance-awesome-technology-map.md) 的同分组条目横向阅读同方向工作。

## 核心信息

| 字段 | 内容 |
|------|------|
| 出处 | Autonomous Robots 2019 |
| 方法名（清单标注） | - |
| 分组 1 | Perception · Scope: Object；Perception Subcategory: Visual |
| 论文 | <https://link.springer.com/article/10.1007/s10514-018-9787-5> |

## 核心机制（归纳）

清单只给出标题、出处与分类标签，**没有**方法摘要。本页不凭标题推测网络结构或训练细节；需要机制与实验请读 [原文](https://link.springer.com/article/10.1007/s10514-018-9787-5)。

### 清单定位与阅读导航

```mermaid
flowchart LR
  LIST["Awesome-Affordance-Learning 清单<br/>分组: Perception · Scope: Object；Perception Subcategory:…"] --> NODE["Towards Affordance Detection for Robot Manipula…<br/>(Autonomous Robots 2019)<br/>(清单索引 · 细节以原文为准)"]
  NODE --> MAP["Affordance 技术地图 · 综述页"]
  NODE --> REL["manipulation / vla 延伸阅读"]
  NODE --> ORIG["原文 / 项目页<br/>(方法与实验核对入口)"]
```

## 评测与指标

- 本页没有搬运原文的 benchmark 与实机指标；评测口径以 [原文](https://link.springer.com/article/10.1007/s10514-018-9787-5) 为准。
- 综述本身不提供跨论文性能排名（见 [综述实体页](../entities/paper-affordance-learning-embodied-ai-survey.md)），不同设置下的数字不可直接比较。

## 与其他工作对比

- 本页不做与具体基线的数值对比；同分组横向对照见 [技术地图](../overview/affordance-awesome-technology-map.md)。
- 若站内另有这篇的深读页，以那一页为准。

## 结论

**本页只提供「Towards Affordance Detection for Robot Manipulation Using Affordance for Part...」在 affordance 综述清单中的坐标与原文入口，不能替代原文。**

- 可确证的只有标题、出处与分类标签；方法与结果未经本页核实。
- 开源状态清单未标注，入库时未打开项目页核查，复现前请自行确认。
- 要深读：从原文入手，再回综述实体页对照 perception → reasoning → action 的位置。

## 源码运行时序图

**不适用**：截至本次核查，未确认该论文公开发布了可独立运行且已检出审计的官方源码仓库（仅论文 PDF/项目页，或所列代码库为空/待发布/尚未检索审计）。

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

## 常见误区与局限

1. 不要把分类标签当作论文结论；标签来自清单维护者的归类。
2. 不要把本页当作方法证明；它只是清单入口。

## 关联页面

- [Affordance 学习综述](../entities/paper-affordance-learning-embodied-ai-survey.md)
- [Awesome-Affordance-Learning 技术地图](../overview/affordance-awesome-technology-map.md)
- [manipulation.md](../tasks/manipulation.md)、[vla.md](../methods/vla.md)

## 参考来源

- [`sources/papers/affordance_awesome_towards-affordance-detection-for-robot-manipulation-usin.md`](../../sources/papers/affordance_awesome_towards-affordance-detection-for-robot-manipulation-usin.md) — 本条目策展摘录
- [`sources/papers/affordance_awesome_catalog.md`](../../sources/papers/affordance_awesome_catalog.md) — 列表总表
- [`sources/repos/awesome-affordance-learning.md`](../../sources/repos/awesome-affordance-learning.md)
- 论文：<https://link.springer.com/article/10.1007/s10514-018-9787-5>

## 推荐继续阅读

- [Awesome-Affordance-Learning 仓库](https://github.com/hq-King/Awesome-Affordance-Learning)
- [原文](https://link.springer.com/article/10.1007/s10514-018-9787-5)
