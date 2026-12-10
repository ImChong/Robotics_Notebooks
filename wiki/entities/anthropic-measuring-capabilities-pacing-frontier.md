---
type: entity
project_id: anthropic-measuring-capabilities-pacing-frontier
project: https://www.anthropic.com/research/measuring-capabilities-pacing-frontier
status: complete
updated: 2026-12-06
tags: [blog, anthropic, evaluation, scaling-laws]
summary: "Jared Kaplan 发布 Anthropic 的预训练损失曲线，并主张将其作为早期能力信号而非唯一的治理阈值。"
original: ../../sources/blogs/anthropic_measuring_capabilities_pacing_frontier_2026_12_04.md
sources:
  - ../../sources/blogs/anthropic_measuring_capabilities_pacing_frontier_2026_12_04.md
related:
  - ../methods/ai-benchmark-evaluation.md
  - ../methods/embodied-agent-benchmarking.md
  - ./paper-scaling-laws-neural-language-models.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
---

# 如何衡量模型能力以调节前沿研发节奏 | Measuring model capabilities for pacing the frontier

## 一句话定义

Anthropic 联合创办人 Jared Kaplan 用公开曲线说明：预训练损失能提前提供趋势，但不应单独决定模型能否推进。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| ECI | Epoch Capabilities Index | 将若干能力基准汇总成一条尺度 |
| AECI | Anthropic ECI | Anthropic 内部的同类聚合指标 |
| RL | Reinforcement Learning | 这里主要指模型后训练中的强化学习 |
| PPL | Perplexity | 在约定数据与计量口径下表述语言模型预测损失的常见形式 |

## 为什么重要

评估往往要在完整后训练前决定是否继续。固定协议量出的预训练损失能较早暴露趋势，也不容易像单个任务基准那样直接顶到满分；但损失不是实战能力、可监督性或风险的上界。

## 核心机制与流程

文章给出三个单指标治理缺口：不包含后训练收益；数据、目标或训练流程变化会改变损失而不一定改变最终能力；只限制预训练可能把投入转向不受同等限制的后训练。下图概括建议的组合观察，不代表已生效的审核制度。

```mermaid
flowchart LR
    A["固定内部协议下的预训练损失"] --> E["联合审查与节奏判断"]
    B["后训练能力与饱和度"] --> E
    C["与风险模型对应的监督评估"] --> E
    D["研发自动化程度与人工监督"] --> E
    E --> F["审计与复核"]
```

## 文中证据

- 图 1：Anthropic 和 OpenAI 的数据集、单位不同，不能用纵轴高低跨实验室给模型排名。
- 图 2：图中的 Claude 用较强的内部设置，OpenAI 模型取公开设置；聚合分数对比并非同设置复现。
- 图 3：文中以 Claude 3.5、3.6、3.7 Sonnet 为例，显示预训练损失近似而 AECI 分别为 130、133、140。它支持“损失不充分”，不单独证明分数变化完全由某一训练阶段导致。

## 与其他评估口径对比

单个基准容易饱和，聚合指标能补覆盖面，但仍依赖题目、权重和模型运行设置。训练算力衡量资源投入，不等价于能力，算法进展会改变两者关系。专门的监督与安全评估，不能由前两者间接替代。

## 源码运行时序图

**不适用**：该节点对应公司/硬件平台、商业系统、课程大纲、综述文章或基准平台实体，未归档并审计可独立运行的核心源码入口。

## 工程实践

把验证集、计量单位和检查点写在损失曲线旁；另外追踪相同任务协议下的后训练效果与失败模式。对具身项目也可类比：不要用训练损失或离线成功率替代闭环任务、故障恢复和人机交互验收。这是工程类比，不是原文的机器人实验结论。

## 局限

这是作者发布的数据与治理提议，不是已达成的行业政策或经独立复核的统一阈值。未确认可取得完整原始数据来复绘三图；跨实验室损失值不能直接对齐。

## 结论

把损失用作早期提示，把实际能力、风险评估和独立审计用于后续判断，不把任何一条曲线当作安全证明。

## 关联页面

- [AI 基准评估](../methods/ai-benchmark-evaluation.md)
- [具身智能体基准评测](../methods/embodied-agent-benchmarking.md)
- [神经语言模型缩放定律](./paper-scaling-laws-neural-language-models.md)
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)：对照代理训练指标与闭环能力验收边界。

## 参考来源

- [Anthropic 原文归档](../../sources/blogs/anthropic_measuring_capabilities_pacing_frontier_2026_12_04.md)

## 推荐继续阅读

- [OpenAI：Perplexity and intelligence](https://openai.com/index/perplexity-and-intelligence/)
