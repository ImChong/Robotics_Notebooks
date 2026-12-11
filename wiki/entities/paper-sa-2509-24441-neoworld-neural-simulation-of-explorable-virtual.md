---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-10-06
arxiv: "2509.24441"
venue: "arXiv 2025"
summary: "A deep learning framework that supports user‑driven object manipulation and physics‑based dynamic simulation, enabling interactive world generation in continuously expanding 3D environments."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
original:
  - ../../sources/papers/sun_awesome_wm_2509_24441_neoworld-neural-simulation-of-explorable.md
sources:
  - ../../sources/papers/sun_awesome_wm_2509_24441_neoworld-neural-simulation-of-explorable.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
---

# NeoWorld

**NeoWorld: Neural Simulation of Explorable Virtual Worlds via Progressive 3D Unfolding** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 037/571** 篇，分组 **113 Interactive World Models & Game Engines**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

A deep learning framework that supports user‑driven object manipulation and physics‑based dynamic simulation, enabling interactive world generation in continuously expanding 3D environments.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- A deep learning framework that supports user‑driven object manipulation and physics‑based dynamic simulation, enabling interactive world generation in continuously expanding 3D environments.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    IMG["单张输入图像 I_i"] --> DEC["分解为前景 / 背景深度层<br/>全景分割 + 深度与法线估计"]
    DEC --> GAU["object-centric Gaussian 层（2.5D）<br/>每个高斯带紧凑实例嵌入 γ（固定码本）"]
    GAU --> SEL["按预定义前景类别与距相机远近选 top-N 物体<br/>或由用户提示指定"]
    SEL --> I23D["image-to-3D（Amodal3R）补全物体"]
    I23D --> ALIGN["对齐到场景<br/>粗对齐：位姿 token 联合扩散<br/>细对齐：深度 + 轮廓 Dice 可微渲染优化"]
    ALIGN --> CHK{"DINOv2 特征相似度 ≥ τ ?"}
    CHK -->|"否"| REV["回退为 2.5D 表示"]
    CHK -->|"是"| HYB["混合场景：2.5D 背景 + 3D 前景"]
    REV --> HYB
    HYB --> CAM["用户移动相机，渲染新视角"]
    CAM --> INP["图像修复补全缺失区域<br/>再做分割与高斯优化、跨视角实例对齐"]
    INP --> GAU
    USER["用户指令（物体操控 / 文本驱动动态）"] --> LLM["LLM（Gemini-2.5-pro）解析<br/>输出目标物体索引 I 与操作属性 A"]
    HYB --> LLM
    LLM --> ANIM["物体变换 / 动画 / MPM 物理仿真"]
    ANIM --> HYB
```

图依据：论文 §3.1–§3.4、Fig.2（模型架构与渲染流水线）；「交互后回到混合场景」的箭头为按 §3.4 叙述归纳。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 037/571 |
| 分组 | 113 Interactive World Models & Game Engines |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2509.24441> |

## 核心机制（归纳）

### 策展导读要点

A deep learning framework that supports user‑driven object manipulation and physics‑based dynamic simulation, enabling interactive world generation in continuously expanding 3D environments.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2509.24441) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **113 Interactive World Models & Game Engines** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「NeoWorld」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **113 Interactive World Models & Game Engines**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **复现边界：** 本页作为策展清单索引节点，未独立公开可运行官方源码入口（见下方核查说明）；若官方后续发布可运行代码仓再补充入口分析。

### 源码运行时序图

**不适用**：已核对 arXiv:2509.24441 全文与清单记录，原文未提供可运行官方开源代码仓库与执行入口。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2509_24441_neoworld-neural-simulation-of-explorable.md`](../../sources/papers/sun_awesome_wm_2509_24441_neoworld-neural-simulation-of-explorable.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2509.24441>
- [arXiv PDF](https://arxiv.org/pdf/2509.24441)：已通读方法部分（实验与附录以略读为准）：§3.1–§3.4 方法

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2509.24441)
