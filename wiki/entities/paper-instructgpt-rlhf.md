---
type: entity
tags: [paper, rlhf, alignment, nlp, openai, post-training]
status: complete
updated: 2026-12-10
arxiv: "2203.02155"
venue: "NeurIPS 2022"
summary: "InstructGPT（arXiv:2203.02155）：SFT + 奖励模型 + PPO 的 RLHF 管线，使 LM 更遵循人类意图——Light-O1 用 RLHF 对齐「先推理再动作」输出格式。"
original: ../../sources/papers/instructgpt_arxiv_2203_02155.md
sources:
  - ../../sources/papers/instructgpt_arxiv_2203_02155.md
  - ../../sources/courses/karpathy_deep_dive_llms_youtube.md
related:
  - ../concepts/supervised-fine-tuning.md
  - ./light-o1.md
  - ../methods/vla.md
  - ../concepts/embodied-scaling-laws.md
---

# InstructGPT（RLHF）

**Training language models to follow instructions with human feedback**（Ouyang et al.，[arXiv:2203.02155](https://arxiv.org/abs/2203.02155)，OpenAI / NeurIPS 2022）提出 **InstructGPT**：在基座 LM 上 **SFT → 训练 reward model → PPO 强化学习**，显著改善 **helpfulness / honesty / harmlessness**，奠定 **ChatGPT 对齐栈**。

## 一句话定义

**用人类偏好当奖励信号，把「大 LM 会写」变成「大 LM 听人话」的三段式 post-training 模板。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RLHF | Reinforcement Learning from Human Feedback | 人类反馈强化学习 |
| SFT | Supervised Fine-Tuning | 示范微调 |
| RM | Reward Model | 拟合人类偏好的标量模型 |
| PPO | Proximal Policy Optimization | 常用 RL 优化器 |
| LM | Language Model | 自回归语言模型 |

## 为什么重要

- **Light-O1 post-training：** Tech Blog [17] 明确用 **RLHF** 对齐 **human intent** 与 **两段式输出**（先语言推理 body 需求，再生成 action）——因 **intent 无 held-out loss**。
- **具身对齐范式：** VLA/VLM 的 **preference / RLHF / DPO** 分支均溯源至此。

## 核心机制

InstructGPT（arXiv:2203.02155）：SFT + 奖励模型 + PPO 的 RLHF 管线，使 LM 更遵循人类意图——Light-O1 用 RLHF 对齐「先推理再动作」输出格式。

```mermaid
flowchart LR
    A["输入观测/条件信号"] --> B["核心建模与策略/估计模块"]
    B --> C["输出控制动作/状态估计"]
```

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心方法管线

```mermaid
flowchart LR
  base["基座 LM"] --> sft["SFT 示范"]
  sft --> rm["训练 Reward Model\n（人类 pairwise 偏好）"]
  rm --> ppo["PPO 优化策略"]
  ppo --> inst["InstructGPT / 对齐模型"]
```

## 实验与评测

- 人类评估：**InstructGPT 1.3B** 可在多维度 **优于未对齐 GPT-3 175B**（论文人类 side-by-side）。
- **Public API 用户** 偏好显著偏向 RLHF 模型。
- **毒性 / 幻觉** 部分改善，但未消除——后续 RLHF/DPO 迭代仍继续。

## 与其他工作对比

| 维度 | InstructGPT / RLHF（本文） | 纯 SFT（只做指令微调） | 偏好直接优化（DPO 一类） |
|------|-----------------------------|------------------------|---------------------------|
| 训练段数 | 三段：SFT → 奖励模型 → PPO | 一段 | 两段：SFT → 直接用偏好对优化 |
| 需要的标注 | 演示 + **成对偏好** | 仅演示 | 仅成对偏好 |
| 工程复杂度 | 高：需维护 RM 与在线 RL 回路 | 低 | 中，无需在线 rollout |
| 主要风险 | 奖励模型被 **reward hacking** | 只学到格式不学到偏好 | 偏好数据覆盖不到的行为不受约束 |

- **本文真正证明的是「对齐比规模便宜」：** **1.3B 的对齐模型在人类 side-by-side 上可以胜过 175B 的未对齐模型**——这条结论的适用对象是 **人类偏好维度**，不是知识量或推理能力，别外推成「小模型更强」。
- **迁到具身场景要换掉什么：** [Light-O1](./light-o1.md) 用同一模板对齐「先推理再动作」的输出格式，但机器人侧的奖励既可来自人类偏好，也可来自 **任务成功率/安全约束**；后者更接近可验证奖励，与本文的主观偏好不是同一类信号。
- **未解决的部分：** 毒性与幻觉只是 **部分改善**；把 RLHF 当作安全性终点，是本文之后一系列对齐工作反复纠正的误读。

## 结论

**RLHF 是「预训练压缩知识 → post-training 对齐用法」的标准第二段；Light-O1 把它搬到「对齐推理-动作格式与人类意图」。**

1. **SFT alone 不够** — 需 preference 信号刻画 subtle quality。
2. **RM + PPO** 成为工业默认（后接 DPO/RLAIF 等变体）。
3. **具身复用：** 同一逻辑用于 **language reasoning trace + action** 对齐。
4. **成本：** 人类标注贵；Light-O1 仅称 **scale RLHF**，细节未开源。
5. **边界：** 原文是 **text**；机器人 **物理安全** 需额外 constraint，不能照搬 RM。

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- [策略优化](../methods/policy-optimization.md) — 延伸阅读，理解策略训练的优化目标。
- [PPO](../methods/ppo.md) — 延伸阅读，优化策略。
- [Light-O1](./light-o1.md) — RLHF post-training 引用方
- [Embodied Scaling Laws](../concepts/embodied-scaling-laws.md)
- [监督微调（SFT）](../concepts/supervised-fine-tuning.md) — 本文三段管线第一段的概念页，含机器人 VLA 中的用法

## 参考来源

- [instructgpt_arxiv_2203_02155.md](../../sources/papers/instructgpt_arxiv_2203_02155.md)
- 论文：<https://arxiv.org/abs/2203.02155>
- [karpathy_deep_dive_llms_youtube](../../sources/courses/karpathy_deep_dive_llms_youtube.md)

## 推荐继续阅读

- [Karpathy Deep Dive LLMs](../../sources/courses/karpathy_deep_dive_llms_youtube.md) — 课程中的 RLHF 章节
