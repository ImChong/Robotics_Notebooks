---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-10-06
arxiv: "2503.20425"
venue: "arXiv 2025"
summary: "Neuro-symbolic world models for socially-aware robot navigation."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
original:
  - ../../sources/papers/sun_awesome_wm_2503_20425_perspective-shifted-neuro-symbolic-world.md
sources:
  - ../../sources/papers/sun_awesome_wm_2503_20425_perspective-shifted-neuro-symbolic-world.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
---

# Perspective-Shifted Neuro-Symbolic World Models

**Perspective-Shifted Neuro-Symbolic World Models: A Framework for Socially-Aware Robot Navigation** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 355/571** 篇，分组 **813 Navigation**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Neuro-symbolic world models for socially-aware robot navigation.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Neuro-symbolic world models for socially-aware robot navigation.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
  D["经验采集：随机策略 50% + A* 专家策略 50%，共 3000 episodes"] --> E["阶段 1 表征学习：卷积编码器 + Gumbel-Softmax 符号潜空间"]
  E --> B["分解信念状态 b：N 个因子，每个因子 K 个离散值"]
  B --> DEC["转置卷积解码器：重建观测"]
  B --> T["FCN 局部转移模型：动作嵌入 → 预测下一步因子"]
  B --> V["逆模型：由相邻潜状态推断动作"]
  DEC --> L["世界模型损失 L = L_VAE + L_forward + L_inverse"]
  T --> L
  V --> L
  B --> P["视角转换算子 Φ(b, x̂α, M)：想象式导航，估计他人信念 b̃α（影响分布 I 的估计）"]
  B --> Q["阶段 2 策略学习：DQN 以自身信念 b 与他人信念 b̃α 为输入"]
  P --> Q
  Q --> A["输出：各离散运动基元的 Q 值"]
```

图依据：论文 §III（A–C）、§IV-B / Fig.2、Fig.3；其中 Fig.2 仅按正文描述核对。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 355/571 |
| 分组 | 813 Navigation |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2503.20425> |

## 核心机制（归纳）

### 策展导读要点

Neuro-symbolic world models for socially-aware robot navigation.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2503.20425) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **813 Navigation** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Perspective-Shifted Neuro-Symbolic World Models」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **813 Navigation**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **复现边界：** 本页作为策展清单索引节点，未独立公开可运行官方源码入口（见下方核查说明）；若官方后续发布可运行代码仓再补充入口分析。

### 源码运行时序图

**不适用**：已核对 arXiv:2503.20425 全文与清单记录，原文未提供可运行官方开源代码仓库与执行入口。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2503_20425_perspective-shifted-neuro-symbolic-world.md`](../../sources/papers/sun_awesome_wm_2503_20425_perspective-shifted-neuro-symbolic-world.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2503.20425>
- [arXiv PDF](https://arxiv.org/pdf/2503.20425)：已通读方法部分（实验与附录以略读为准）：§III（方法）、§IV（实验设定与结果）

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2503.20425)
