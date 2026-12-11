---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-10-06
arxiv: "2605.16395"
venue: "arXiv 2026"
summary: "Redefines world models as fully differentiable physics engines with a decoupled neural architecture (OrbiSim‑Dynamics and OrbiSim‑Vision), supporting end‑to‑end differentiable contact modelling, gradient‑based policy opt"
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
original:
  - ../../sources/papers/sun_awesome_wm_2605_16395_orbisim-world-models-as-differentiable-p.md
sources:
  - ../../sources/papers/sun_awesome_wm_2605_16395_orbisim-world-models-as-differentiable-p.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
---

# OrbiSim

**OrbiSim: World Models as Differentiable Physics Engines for Embodied Intelligence** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 027/571** 篇，分组 **112 Differentiable Physics Engines & Neural Simulators**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Redefines world models as fully differentiable physics engines with a decoupled neural architecture (OrbiSim‑Dynamics and OrbiSim‑Vision), supporting end‑to‑end differentiable contact modelling, gradient‑based policy optimisation, and physical reasoning under sparse rewards.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Redefines world models as fully differentiable physics engines with a decoupled neural architecture (OrbiSim‑Dynamics and OrbiSim‑Vision), supporting end‑to‑end differentiable contact modelling, gradient‑based policy optimisation, and physical reasoning under sparse rewards.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
  A["统一资产与世界表示 (§3.1)<br/>物理状态 x_t / 静态场景描述 x̄<br/>资产属性 + 世界配置"] --> B["OrbiSim-Dynamics (§3.2)<br/>对象级 token：机器人 + N 个物体<br/>Transformer Coupling Module (AdaLN 注入动作与属性)"]
  B --> C["GRU 递归更新 h_t<br/>transition 预测潜状态<br/>解码为下一步物理状态 x̂_t"]
  C --> D["OrbiSim-Vision (§3.3)<br/>以预测状态 x̂_t 与 x̄ 为条件<br/>潜空间扩散 U-Net + 前 K 帧上下文"]
  D --> E["VAE 解码为下一帧观测 ô_t"]
  C --> F["可微 rollout (§3.4)"]
  E --> F
  F --> G["梯度控制优化<br/>终端奖励反传到动作/策略参数"]
  F --> H["Real-to-Sim 物理参数推断 η<br/>状态或图像差异 L_SysID"]
  G <--> I["交替协同优化<br/>固定动作更新 η，固定 η 优化动作"]
  H <--> I
```

图依据：论文 §3.1–3.4 / Fig.2、Fig.3

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 027/571 |
| 分组 | 112 Differentiable Physics Engines & Neural Simulators |
| 出处 | arXiv 2026 |
| 论文 | <https://arxiv.org/abs/2605.16395> |

## 核心机制（归纳）

### 策展导读要点

Redefines world models as fully differentiable physics engines with a decoupled neural architecture (OrbiSim‑Dynamics and OrbiSim‑Vision), supporting end‑to‑end differentiable contact modelling, gradient‑based policy optimisation, and physical reasoning under sparse rewards.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2605.16395) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **112 Differentiable Physics Engines & Neural Simulators** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「OrbiSim」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **112 Differentiable Physics Engines & Neural Simulators**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **复现边界：** 本页作为策展清单索引节点，未独立公开可运行官方源码入口（见下方核查说明）；若官方后续发布可运行代码仓再补充入口分析。

### 源码运行时序图

**不适用**：已核对 arXiv:2605.16395 全文与清单记录，原文未提供可运行官方开源代码仓库与执行入口。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2605_16395_orbisim-world-models-as-differentiable-p.md`](../../sources/papers/sun_awesome_wm_2605_16395_orbisim-world-models-as-differentiable-p.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2605.16395>
- [arXiv PDF](https://arxiv.org/pdf/2605.16395)：已通读方法部分（实验与附录以略读为准）：§3 OrbiSim 全部小节（§3.1–3.4）；§4 实验略读

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2605.16395)
