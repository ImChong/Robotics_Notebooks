---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-12-10
arxiv: "1612.00341"
venue: "arXiv 2016"
summary: "Compositional object-based approach to learning physical dynamics."
original: ../../sources/papers/sun_awesome_wm_1612_00341_npe-a-compositional-object-based-approac.md
sources:
  - ../../sources/papers/sun_awesome_wm_1612_00341_npe-a-compositional-object-based-approac.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
---

# NPE

**NPE: A Compositional Object-Based Approach to Learning Physical Dynamics** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 130/571** 篇，分组 **45 Object-Centric World Models**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Compositional object-based approach to learning physical dynamics.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Compositional object-based approach to learning physical dynamics.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    STATE["对象级状态向量（位置、速度等外在属性，质量、类型、尺寸等内在属性）：输入 t−1 与 t 两个时刻"] --> FOCUS["逐个选定焦点对象 f"]
    FOCUS --> MASK["邻域掩码 1[‖pc − pf‖ < N(of)] 选出上下文对象 c（类似碰撞检测的 broad phase）"]
    MASK --> PAIR["成对因子分解：构造 (of, oc) 对"]
    PAIR --> ENC["编码器 fenc：对每一对输出交互编码 ec,f"]
    ENC --> SUM["对所有上下文对象的编码求和（可加性，类似力的叠加）"]
    SUM --> CAT["与焦点对象过去状态拼接"]
    FOCUS --> CAT
    CAT --> DEC["解码器 fdec（前馈网络）：预测速度变化 Δv"]
    DEC --> UPD["v[t+1] = v[t] + Δv，并用速度一阶近似更新位置"]
```

图依据：论文 §2.1（Fig. 2b）。

## 核心机制（归纳）

### 策展导读要点

Compositional object-based approach to learning physical dynamics.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 130/571 |
| 分组 | 45 Object-Centric World Models |
| 出处 | arXiv 2016 |
| 论文 | <https://arxiv.org/abs/1612.00341> |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/1612.00341) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **45 Object-Centric World Models** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「NPE」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **45 Object-Centric World Models**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 常见误区与局限

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_1612_00341_npe-a-compositional-object-based-approac.md`](../../sources/papers/sun_awesome_wm_1612_00341_npe-a-compositional-object-based-approac.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/1612.00341>
- [arXiv PDF](https://arxiv.org/pdf/1612.00341)：已通读方法部分（实验与附录以略读为准）：摘要、§1、§2（2.1 NPE、2.2 基线）、§3 实验设定开头；§3 各实验结果与误差分析略读

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/1612.00341)
