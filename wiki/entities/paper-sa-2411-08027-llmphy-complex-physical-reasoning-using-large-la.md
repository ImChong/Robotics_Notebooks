---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-10-06
arxiv: "2411.08027"
venue: "arXiv 2024"
summary: "A zero‑shot black‑box optimisation framework that combines LLMs’ physical knowledge and program synthesis capabilities with built‑in world models in modern physics engines."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/sun_awesome_wm_2411_08027_llmphy-complex-physical-reasoning-using.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
original: ../../sources/papers/sun_awesome_wm_2411_08027_llmphy-complex-physical-reasoning-using.md
---

# LLMPhy

**LLMPhy: Complex Physical Reasoning Using Large Language Models and World Models** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 040/571** 篇，分组 **114 Physics Simulation & Engine Integration**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

A zero‑shot black‑box optimisation framework that combines LLMs’ physical knowledge and program synthesis capabilities with built‑in world models in modern physics engines.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- A zero‑shot black‑box optimisation framework that combines LLMs’ physical knowledge and program synthesis capabilities with built‑in world models in modern physics engines.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    A["任务实例 T：多视角查询图 x_g + 辅助视频 X_T + 任务描述与模拟器 API 提示 I"] --> P1
    subgraph P1["阶段 1：推断物理参数 Φ"]
        T1["τ：从 X_T 提取物体中心 3D 轨迹"] --> L1["LLM_1 生成含物理参数 Φ 的 Python 程序 π(Φ)"]
        L1 --> S1["物理引擎 SIM 执行程序，得到模拟轨迹"]
        S1 --> E1["与 τ(X_T) 求 L2 轨迹误差"]
        E1 -->|"误差 > ε：程序 + Error 拼回提示"| L1
    end
    A --> P2
    subgraph P2["阶段 2：布局估计 Ψ"]
        L2["LVLM 读 x_g，生成含 (type, location, color) 的程序 π(Ψ)"] --> S2["SIM 渲染重建初始帧"]
        S2 --> E2["与 x_g 比较 PSNR"]
        E2 -->|"未达标：反馈拼回提示"| L2
    end
    P1 -->|"Φ*"| F["以 Φ*、Ψ* 前向模拟，取各物体末状态"]
    P2 -->|"Ψ*"| F
    F --> G["匹配候选答案集 O，得到答案子集 A"]
```

图依据：论文 §3.1–3.3、Alg. 1 / Fig. 2。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 040/571 |
| 分组 | 114 Physics Simulation & Engine Integration |
| 出处 | arXiv 2024 |
| 论文 | <https://arxiv.org/abs/2411.08027> |

## 核心机制（归纳）

### 策展导读要点

A zero‑shot black‑box optimisation framework that combines LLMs’ physical knowledge and program synthesis capabilities with built‑in world models in modern physics engines.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2411.08027) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **114 Physics Simulation & Engine Integration** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「LLMPhy」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **114 Physics Simulation & Engine Integration**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **LLM 程序综合与物理参数辨识闭环**：依据 `arXiv:2411.08027`，LLMPhy 让 LLM 生成带待辨识质量/摩擦参数 $\theta$ 的仿真代码，并用 CMA-ES 等黑盒优化迭代对齐观测轨迹与物理引擎回放；工程实现须控制仿真重放预算上限（清单未直接挂载 Git 源码）。

## 源码运行时序图

> 不适用：本条目为基于 `arXiv:2411.08027` 的论文实体节点，清单元数据与归档未直接绑定可运行 Git 源码仓库，无源码入口可供绘制运行时序图。

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2411_08027_llmphy-complex-physical-reasoning-using.md`](../../sources/papers/sun_awesome_wm_2411_08027_llmphy-complex-physical-reasoning-using.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2411.08027>
- [arXiv PDF](https://arxiv.org/pdf/2411.08027)：已通读方法部分（实验与附录以略读为准）：§2–§3（相关工作、方法）、§4 实验设定

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2411.08027)
