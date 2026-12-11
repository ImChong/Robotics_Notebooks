---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-10-06
arxiv: "2606.24597"
venue: "arXiv 2026"
summary: "First native language world models (35B-A3B and 397B-A17B) simulating agentic environments across 7 domains via long CoT reasoning, trained on >10M interaction trajectories."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
original:
  - ../../sources/papers/sun_awesome_wm_2606_24597_qwen-agentworld-language-world-models-fo.md
sources:
  - ../../sources/papers/sun_awesome_wm_2606_24597_qwen-agentworld-language-world-models-fo.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
---

# Qwen-AgentWorld

**Qwen-AgentWorld: Language World Models for General Agents** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 065/571** 篇，分组 **41 Language-Based World Models**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

First native language world models (35B-A3B and 397B-A17B) simulating agentic environments across 7 domains via long CoT reasoning, trained on >10M interaction trajectories.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- First native language world models (35B-A3B and 397B-A17B) simulating agentic environments across 7 domains via long CoT reasoning, trained on >10M interaction trajectories.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    D["环境轨迹数据：专用 Agent 基础设施 / 开放交互轨迹 / 内部 Agentic 轨迹<br/>统一轨迹格式：系统提示 + 动作(user 轮) + 观测(assistant 轮)"]
    D --> CPT["阶段 1 CPT：注入世界知识<br/>非思考轨迹 + 专业领域语料<br/>下一 token 预测，turn 级信息论 loss masking"]
    CPT --> SFT["阶段 2 SFT：激活下一状态预测<br/>显式思考链（拒绝采样，三条 rollout 取优）"]
    SFT --> RL["阶段 3 RL（GSPO）：提升模拟保真度<br/>奖励 = 五维 rubric（LLM judge）与规则校验器按 9:1 组合"]
    RL --> LWM["Qwen-AgentWorld 语言世界模型<br/>ô(t+1) = f(c, o≤t, a≤t)，覆盖 7 个域"]
    LWM --> BENCH["AgentWorldBench 评测<br/>参照真实观测的 LLM judge：Format / Factuality / Consistency / Realism / Quality"]
    LWM --> A1["应用 I：解耦的环境模拟器<br/>Agent 与世界模型是两个模型"]
    A1 --> A1a["可扩展环境：由少量真实轨迹合成 4k 个 OpenClaw 环境做 Sim RL"]
    A1 --> A1b["可控模拟：自然语言指令控制扰动（如对抗性片段）做 Sim RL"]
    LWM --> A2["应用 II：统一的 Agent 基础模型<br/>单轮、无工具调用的 LWM RL 预热"]
    A2 --> A2a["不再额外微调，直接在多轮工具调用的 Agent 基准上评测"]
```

图依据：论文 §2.3、§3（Fig. 5）、§4、§6.1–6.2（Fig. 1）

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 065/571 |
| 分组 | 41 Language-Based World Models |
| 出处 | arXiv 2026 |
| 论文 | <https://arxiv.org/abs/2606.24597> |

## 核心机制（归纳）

### 策展导读要点

First native language world models (35B-A3B and 397B-A17B) simulating agentic environments across 7 domains via long CoT reasoning, trained on >10M interaction trajectories.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2606.24597) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **41 Language-Based World Models** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Qwen-AgentWorld」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **41 Language-Based World Models**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **复现边界：** 本页作为策展清单索引节点，未独立公开可运行官方源码入口（见下方核查说明）；若官方后续发布可运行代码仓再补充入口分析。

### 源码运行时序图

**不适用**：已核对 arXiv:2606.24597 全文与清单记录，原文未提供可运行官方开源代码仓库与执行入口。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2606_24597_qwen-agentworld-language-world-models-fo.md`](../../sources/papers/sun_awesome_wm_2606_24597_qwen-agentworld-language-world-models-fo.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2606.24597>
- [arXiv PDF](https://arxiv.org/pdf/2606.24597)：已通读方法部分（实验与附录以略读为准）：§2.3、§3 训练配方（3.1–3.4）、§4 AgentWorldBench、§6.1–6.2 应用；其余章节与附录未读

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2606.24597)
