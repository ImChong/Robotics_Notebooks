---
type: entity
project_id: anthropic-neuron-basis-theory
project: https://alignment.anthropic.com/2026/neuron-basis-theory/
venue: Anthropic Alignment Science Blog（官方技术研究文章）
tags: [anthropic, mechanistic-interpretability, neural-networks, llm]
status: complete
updated: 2026-12-10
summary: "Anthropic 用带符号输出方向、J-lens 和因果消融重审神经元多义性、跨层基底与事实回忆，证据限于实验模型与筛选范围。"
related:
  - ./paper-anthropic-neuron-basis-applications.md
  - ./paper-neurons-as-interpretable-basis.md
  - ../concepts/mechanistic-interpretability.md
  - ../concepts/deep-learning-foundations.md
  - ../methods/ai-benchmark-evaluation.md
sources:
  - ../../sources/papers/anthropic-neuron-basis-theory.md
original: ../../sources/papers/anthropic-neuron-basis-theory.md
---

# Returning to the Neuron Basis for Interpretability, Part 1: Answering Three Objections｜回到神经元基底（上）：重新检验三项质疑

## 一句话定义

> **一句话定义**：Anthropic 将 Transformer MLP 神经元视为向残差流写入带符号固定方向的单元，以输出读出和因果干预分别检验多义性、跨层表征及事实回忆。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| MLP | Multi-Layer Perceptron | Transformer 中产生神经元更新的前馈子层 |
| SwiGLU | Swish-Gated Linear Unit | gate 与 up 分支相乘的门控激活 |
| J-lens | Jacobian Lens | 以各层到末层残差流的雅可比近似该方向对输出词汇的影响 |
| SAE | Sparse Autoencoder | 从激活中学习稀疏特征字典的互补方法 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 作者 | Jasmine Shone、Lisa Dunlap |
| 机构 | 安索罗匹克（Anthropic） |
| 发表日期 | 2026-11-23；团队官方技术文章 |
| 研究对象 | Llama-3.1-8B-Instruct、Qwen3-8B、Qwen3-14B、OLMo-3-32B |
| 系列配套 | [应用篇：零标签检测、引导与审计](./paper-anthropic-neuron-basis-applications.md) |

## 为什么重要

要解释模型为什么给出一个输出，先分开“什么输入会激活这个单元”和“它激活后写了什么”。一个神经元可以在看似无关的输入上响应，却向下游贡献同一种信息。这个区分把[机制可解释性](../concepts/mechanistic-interpretability.md)中的语义标签变成可以用行为测量来否证的假说。

## 核心原理与方法

1. **分解神经元贡献**：SwiGLU 激活为 `a = SiLU(g·x)(u·x)`，该神经元向残差流写入 `a·w`，其中 `w` 是 down projection 的一列。正负方向分开，避免把开放门控下的有效负激活与闭合门控的微量泄漏混为一谈。
2. **先读方向，再验因果**：J-lens 用下游一阶近似构建词汇方向，按与 `w` 的余弦返回候选只是解释假说；J-share 衡量最多 25 个词汇方向的非负组合可解释多少向量方差。再依据消融、重采样替换或等范数注入对照看输出变化。
3. **区分三类多义**：不同输入却写同一含义；正负符号写不同含义；以及同一符号写两种无关含义。只有最后一类在一次激活中同时贡献两种无关概念。
4. **追踪跨层和事实路径**：把选定方向注入不同层检验其词汇效应，另比较同一概念在各层写入的不同侧面；用虚构主体、同层随机神经元和改写提示区分直接写答案、由属性间接支持答案及注意力搬运。

### 项目流程图

```mermaid
flowchart LR
  A["模型权重与真实激活"] --> B["拆分输入门控与带符号的输出方向"]
  B --> C["J-lens 词汇读出与 J-share"]
  C --> D["同符号多义：消融和语义对照"]
  C --> E["跨层语义：等范数注入与随机对照"]
  C --> F["事实回忆：主体对照和重采样消融"]
  D --> G["解释的因果证据及适用边界"]
  E --> G
  F --> G
```

## 实验与评测

| 实验 | 作者报告 | 解读边界 |
|---|---|---|
| J-share 读出盲评（图 2） | 高、中、低组与激活语境相关的判定比例分别为 **73%、31%、19%**，两种对照平均约 4–6% | 相关判定含弱关联；来自模型判读，不是全模型神经元可解释率 |
| 同符号多义（附录 B） | 中层随机样本中，在下一词概率上效果可测的带符号方向约 **1% 或更少**；定向筛查四模型累计验证 **35 个** | 样本、检测阈值和搜索范围限制外推；35 不是随机样本分子 |
| 跨层注入（表 C1） | 最后 10% 层以前，筛选后的概念–层配对中直接方向 **93.0–99.6%**、间接方向 **90.4–97.5%** 超过等幅随机对照 | 先筛选在原层有足够强效应的词；不表示所有层的表示完全相同 |
| 事实回忆（图 5、表 D1） | Llama-3.1-8B-Instruct 的 **18** 项事实中，仅消融直接答案单元后 **15** 项仍答对；让这 15 项换掉首选答案需要联合处理 **44–273** 个可读单元 | 依据有限改写的首 token 排名；没有识别唯一或最小电路，更不是参数级删除 |

## 与其他工作对比

| 研究 | 读什么 / 验什么 |
|---|---|
| [Goodfire：Neurons as an Interpretable Basis](./paper-neurons-as-interpretable-basis.md) | 研究 MoE 的强激活、上下游子电路与模式；本篇用带符号输出读出及干预重审三项理论反对意见 |
| [Locating and Editing Factual Associations in GPT](https://rome.baulab.info/) | 因果追踪和权重编辑；本篇跟踪可读的直接与间接路径，不把固定层或位置视为通用记忆槽 |
| [机器人基础模型因果分析](./paper-robot-foundation-model-causal-analysis.md) | 机器人评估要看实际动作分布、闭环效果与受控对照；本文的词汇读出没有直接提供机器人证据 |

## 结论

**原生神经元方向可作为有用的因果分析单位，但仅靠激活标签不足以解释模型，也不能据此否定全模型的特征叠加。**

1. 用输出方向、符号和输入上下文共同产生假说，再做等范数随机对照。
2. 跨层可迁移与在每层写入同一语义并不等价；报告层区间及筛选条件。
3. 多条因果路径可能共同支撑答案；同时观察排名、概率与提示改写，不将一次失效作永久删除证据。
4. 做机器人模型迁移时，用环境状态、动作和成功率验证，而不把文本词汇读出当作控制证据。

## 源码运行时序图

**不适用**：截至本次核查，未确认该论文公开发布了可独立运行且已检出审计的官方源码仓库（仅论文 PDF/项目页，或所列代码库为空/待发布/尚未检索审计）。

## 工程实践

把读出作为候选生成步骤，实际实验以[深度学习基础](../concepts/deep-learning-foundations.md)中的残差计算为定位起点，并沿用[基准评测](../methods/ai-benchmark-evaluation.md)的随机/虚构主体对照、改写与保留集设计。对公开权重先从有明确正确答案的无害题（如书名与作者）做小样本检查；不要混淆统计相关、必要性和充分性。

| 项目 | 状态 |
|---|---|
| 源码运行时序图 | **不适用**：官方全文和附录引用既有的 J-lens 文件和公开模型，没有列出本篇实验的独立可运行实现或命令（核对至 2026-11-29） |

## 局限与风险

- J-lens 为一阶、平均输入上的词汇近似；低 J-share 仍可能有可读的注意力作用，不能视为无功能。
- 四模型实证不意味着所有模型族、上下文或弱激活行为都遵循同一结论。事实追踪只覆盖一款语言模型、三类关系。
- 没有机器人、真实动作安全或端到端系统的实验数据。

## 关联页面

- [应用篇：使用神经元做安全研究](./paper-anthropic-neuron-basis-applications.md)
- [机制可解释性](../concepts/mechanistic-interpretability.md)
- [基准评测](../methods/ai-benchmark-evaluation.md)

## 参考来源

- [Anthropic 理论篇官方原文归档](../../sources/papers/anthropic-neuron-basis-theory.md)
- [Anthropic 理论篇官方全文](https://alignment.anthropic.com/2026/neuron-basis-theory/)
- [Anthropic 应用篇官方原文归档](../../sources/papers/anthropic-neuron-basis-applications.md)

## 推荐继续阅读

- [Zoom In: An Introduction to Circuits（Distill）](https://distill.pub/2020/circuits/zoom-in/)
