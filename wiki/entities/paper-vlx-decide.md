---
type: entity
project_id: vlx-decide
tags: [paper, robot-learning]
status: complete
updated: 2026-12-10
arxiv: "2612.11416"
code: https://github.com/om-ai-lab/VLX-Decide
original:
  - ../../sources/papers/vlx-decide.md
sources:
  - ../../sources/papers/vlx-decide.md
  - ../../sources/repos/vlx-decide.md
related:
  - ../methods/vla.md
  - ../methods/ai-benchmark-evaluation.md
summary: "§3–5 将选项、二元验证和序数输出规范成候选决策问题，Mixture of Readouts 融合答案代码与基于候选表征的匹配分数。"
---

# 面向数字与物理环境多模态智能体的系统一决策模型 / VLX-Decide: A System One Model for Multimodal Agents across Digital and Physical Environments

## 一句话定义

§3–5 将选项、二元验证和序数输出规范成候选决策问题，Mixture of Readouts 融合答案代码与基于候选表征的匹配分数。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| MoR | Mixture of Readouts | 两类候选读出混合 |
| VLA | Vision-Language-Action | 视觉语言动作策略或实验对照 |
| SR | Success Rate | 任务达成比例，区别于过程或归一化分数 |

## 为什么重要

| 项 | 内容 |
|---|---|
| 机构 | Om AI Research |
| 论文 | arXiv:2612.11416v1 |

## 核心原理

§3–5 将选项、二元验证和序数输出规范成候选决策问题，Mixture of Readouts 融合答案代码与基于候选表征的匹配分数。候选可含截图区域或从外部生成的机器人轨迹，不从像素直接合成低层动作。

```mermaid
flowchart LR
  N0["智能体生成有限候选"] --> N1
  N1["渲染观测和候选并分配答案代码"] --> N2
  N2["单次前向计算代码与匹配读出"] --> N3
  N3["门控混合候选得分"] --> N4
  N4["调用方选项与执行"]
```

## 源码运行时序图

**不适用。** 官方仓仅说明与图表，未发布模型入口及权重。

## 工程实践

官方仓仅说明与图表，未发布模型入口及权重。

## 评测

§6–7 MADI6 为机会校正的百分制分数，27B 为 85.9、2B 为 80.4、D3-ultra 为 71.2；多候选 +4.1 点来自文本受控实验，均不代表真机成功率。部署先检查候选覆盖、候选顺序敏感性及选错后的拒绝机制。

## 对比与消融

单次读出胜在在给定有限候选中比较概率；需要自由生成轨迹时仍需动作产生器，也要测候选集中是否包含正确动作。

## 局限与风险

结果只覆盖原文的机器、任务与评测条件；本次收录不构成独立复验。

## 结论

复现时先对齐 **智能体生成有限候选** 的输入条件，再对照原文结果。

- 单独记录 **门控混合候选得分** 的效果，不以模块指标替代端到端结果。
- 保留论文基线、样本数与试验设置，分开报告成功率和其他分数。
- 公开内容以本页所列版本为准，不用演示或发布承诺替代实现。

## 关联页面

- [VLA（Vision-Language-Action）](../methods/vla.md)
- [AI Model and Agent Benchmark Evaluation · AI 模型与智能体基准评测](../methods/ai-benchmark-evaluation.md)

## 参考来源

- [vlx-decide · papers](../../sources/papers/vlx-decide.md)
- [vlx-decide · repos](../../sources/repos/vlx-decide.md)

## 推荐继续阅读

- [VLX-Decide: A System One Model for Multimodal Agents across Digital and Physical Environments](https://arxiv.org/abs/2612.11416v1)
