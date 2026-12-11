---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-10-06
arxiv: "2410.19923"
venue: "arXiv 2024"
code: https://github.com/j0hngou/LLMCWM/
summary: "Bridges LLMs and causal world models for language agents with causal reasoning."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
original:
  - ../../sources/papers/sun_awesome_wm_2410_19923_llmcwm-language-agents-meet-causality-br.md
sources:
  - ../../sources/papers/sun_awesome_wm_2410_19923_llmcwm-language-agents-meet-causality-br.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
---

# LLMCWM

**LLMCWM: Language Agents Meet Causality – Bridging LLMs and Causal World Models** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 061/571** 篇，分组 **41 Language-Based World Models**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Bridges LLMs and causal world models for language agents with causal reasoning.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Bridges LLMs and causal world models for language agents with causal reasoning.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TB
    subgraph CWM["因果世界模型 CWM (基于 BISCUIT)"]
        X["图像观测 X_t"] --> AE["Autoencoder e_ψ<br/>(压缩，因果变量仍纠缠)"]
        AE --> NF["Normalizing Flow f_φ (RealNVP)<br/>解耦因果变量 → 潜变量 z_t"]
        L["文本动作描述 L_t"] --> TE["文本编码器 L_e<br/>(编码器式语言模型 + 可训练头)"]
        NF --> TM["因果转移模型 p_ω<br/>(BISCUIT 结构化转移)"]
        TE --> TM
        TM --> Z1["下一状态潜变量 z_t+1"]
        Z1 --> CM["Causal Mapper m_θ<br/>潜变量 → 因果变量估计 Ĉ"]
        CM --> SD["State Descriptor s (规则式)<br/>生成自然语言状态描述 ℓ"]
    end
    subgraph PLAN["规划：RAP-MCTS 变体"]
        P1["LLM 智能体 (LLaMA 3)<br/>基于当前状态提议动作"] --> P2["CWM 模拟动作结果"]
        P2 --> P3["LLM 评估状态-动作质量<br/>(intuition + self-evaluation 奖励)"]
        P3 --> P4["选择动作并展开搜索树<br/>直至规划终止"]
        P4 -->|"迭代"| P1
    end
    SD -->|"文本状态描述返回给 LLM"| P1
    P1 -.->|"动作文本"| L
    Z1 -.->|"后续步在潜空间自回归，无需解码回图像"| TM
```

图依据：论文 §4（Fig. 2 CWM 单步 roll-out）、§4.2 估计与推断、§6.3 规划方法（Fig. 1、RAP-MCTS，附录 J 仅据正文提及）。规划环中动作文本回到 CWM、状态描述回到 LLM 的箭头为按 Fig. 1 图注与 §6.3 描述的归纳。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 061/571 |
| 分组 | 41 Language-Based World Models |
| 出处 | arXiv 2024 |
| 论文 | <https://arxiv.org/abs/2410.19923> |
| 代码/项目 | <https://github.com/j0hngou/LLMCWM/> |

## 核心机制（归纳）

### 策展导读要点

Bridges LLMs and causal world models for language agents with causal reasoning.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2410.19923) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **41 Language-Based World Models** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「LLMCWM」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **41 Language-Based World Models**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **源码核查（`j0hngou/LLMCWM@7057682`）：** 仓内含 223 个源码/配置条目，关键入口为 `experiments/train_ae.py`, `experiments/train_nf.py`, `experiments/train_vae.py`。

### 源码运行时序图

已浅克隆并核查官方仓库 `j0hngou/LLMCWM@7057682`（223 个源码/配置条目；入口文件：`experiments/train_ae.py`, `experiments/train_nf.py`, `experiments/train_vae.py`, `llm-reasoners/examples/AQuA_cot/inference_new.py`）。

```mermaid
sequenceDiagram
    actor User as "User / CLI"
    participant Entry as "experiments/train_ae.py"
    participant Runner as "llm-reasoners/examples/AQuA_cot/inference_new.py (CoTReasoner, m"
    participant Repo as "j0hngou/LLMCWM Core"
    User->>Entry: 启动执行（bash    git clone https://github.com/j0hngou/LLMCWM.git）
    Entry->>Repo: 解析配置与构建数据集 / 模型实例
    Repo-->>Entry: 输出训练权重 / 运行状态或配置环境
    User->>Runner: 调用下游脚本（llm-reasoners/examples/AQuA_cot/inference_new.py）
    Runner->>Repo: 执行前向预测 / 推理采样 / 评测指标计算
    Repo-->>User: 返回评估结果或生成序列输出
```

图依据：仓库 `j0hngou/LLMCWM`（commit `7057682`）目录结构与入口脚本静态核对，未本地执行训练。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2410_19923_llmcwm-language-agents-meet-causality-br.md`](../../sources/papers/sun_awesome_wm_2410_19923_llmcwm-language-agents-meet-causality-br.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2410.19923>
- [arXiv PDF](https://arxiv.org/pdf/2410.19923)：已通读方法部分（实验与附录以略读为准）：§3 背景、§4 CWM 与语言接口、§4.2 估计与推断、§6.3 规划设置。

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2410.19923)
