---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2027-01-02
arxiv: "2501.06605"
venue: "arXiv 2025"
summary: "LLM-assisted multi-view world model for long-horizon robotic manipulation."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/sun_awesome_wm_2501_06605_robohorizon-an-llm-assisted-multi-view-w.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
original: ../../sources/papers/sun_awesome_wm_2501_06605_robohorizon-an-llm-assisted-multi-view-w.md
authors:
  - "Zixuan Chen"
  - "Jing Huo"
  - "Yangtao Chen"
  - "Yang Gao"
---

# RoboHorizon

**RoboHorizon: An LLM-Assisted Multi-View World Model for Long-Horizon Robotic Manipulation** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 328/571** 篇，分组 **812 Manipulation**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2501.06605v3 作者元数据](https://arxiv.org/abs/2501.06605v3)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

LLM-assisted multi-view world model for long-horizon robotic manipulation.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- LLM-assisted multi-view world model for long-horizon robotic manipulation.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    L["任务语言描述"] --> R1["Recognize：LLM 多阶段计划描述器"]
    R1 --> R2["LLM 稠密奖励生成器<br/>输出各阶段奖励代码(GPT-4o)"]
    MV["多视角演示"] --> K["Sense：关键帧发现<br/>近零关节速度、夹爪状态不变"]
    K --> KM["KMV-MAE<br/>view&tube 掩码，ViT 编码/解码<br/>重建像素并预测奖励"]
    R2 --> KM
    KM --> W["Plan：RoboHorizon 世界模型(RSSM 变体)<br/>以冻结的 KMV-MAE 表示为输入"]
    W --> A["Act：DreamerV2 式 actor-critic<br/>想象长度 H = 关键视野长度，辅以行为克隆损失"]
    R2 --> A
    A --> E["长时域操作执行"]
```

图依据：论文 §3.1-3.5、Fig. 1 / Fig. 2。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 328/571 |
| 分组 | 812 Manipulation |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2501.06605> |

## 核心机制（归纳）

### 策展导读要点

LLM-assisted multi-view world model for long-horizon robotic manipulation.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2501.06605) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **812 Manipulation** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「RoboHorizon」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **812 Manipulation**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **多视角 RSPA 阶段协同**：依据 `arXiv:2501.06605`，RoboHorizon 以 Recognize-Sense-Plan-Act 管线融合 LLM 子目标分解与多视角世界模型（稀疏奖励与长程视觉特征建模），实作需重点平衡多视角重建开销与控制闭环频率（清单未挂载官方源码）。

## 源码运行时序图

> 不适用：本条目为基于 `arXiv:2501.06605` 的论文实体节点，清单元数据未绑定可运行官方源码仓库，无源码入口可供绘制运行时序图。

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2501_06605_robohorizon-an-llm-assisted-multi-view-w.md`](../../sources/papers/sun_awesome_wm_2501_06605_robohorizon-an-llm-assisted-multi-view-w.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2501.06605>
- [arXiv PDF](https://arxiv.org/pdf/2501.06605)：已通读方法部分（实验与附录以略读为准）：§3（3.1-3.5）与实验设定；§4 结果与附录略读

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2501.06605)
