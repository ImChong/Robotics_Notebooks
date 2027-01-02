---
type: entity
tags: [paper, optimization, llm-training, muon, moonshot, moe]
status: complete
updated: 2027-01-02
arxiv: "2502.16982"
venue: "arXiv preprint"
code: "https://github.com/MoonshotAI/Moonlight"
summary: "Moonshot AI 证明 Muon 可扩展至 Billion-scale LLM：解耦 WD + per-parameter update scale 两技巧使大模型开箱可训；Moonlight 3B/16B MoE 相对 AdamW 约 2× 计算效率。"
original: ../../sources/papers/muon_optimizer_primary_refs.md
sources:
  - ../../sources/papers/muon_optimizer_primary_refs.md
related:
  - ../methods/muon.md
  - ../comparisons/deep-learning-optimizers.md
  - ../methods/adamw.md
  - ../concepts/transformer.md
authors:
  - "Jingyuan Liu"
  - "Jianlin Su"
  - "Xingcheng Yao"
  - "Zhejun Jiang"
  - "Guokun Lai"
  - "Yulun Du"
  - "Yidao Qin"
  - "Weixin Xu"
  - "Enzhe Lu"
  - "Junjie Yan"
  - "Yanru Chen"
  - "Huabin Zheng"
  - "Yibo Liu"
  - "Shaowei Liu"
  - "Bohong Yin"
  - "Weiran He"
  - "Han Zhu"
  - "Yuzhi Wang"
  - "Jianzhou Wang"
  - "Mengnan Dong"
  - "Zheng Zhang"
  - "Yongsheng Kang"
  - "Hao Zhang"
  - "Xinran Xu"
  - "Yutao Zhang"
  - "Yuxin Wu"
  - "Xinyu Zhou"
  - "Zhilin Yang"
---

# Muon is Scalable for LLM Training（arXiv:2502.16982）

**Muon is Scalable for LLM Training** 是 **月之暗面（Moonshot AI）** 发表的 Muon **第一篇大规模验证论文**（arXiv:2502.16982），也是目前引用最多、影响力最大的 Muon 工作。论文证明：在正确配置 **Weight Decay** 与 **Per-parameter Update Scale** 后，基于矩阵正交化的 Muon 可直接用于 **Billion-scale LLM** 预训练，无需大量额外超参搜索。

> 署名核对（2027-01-02）：[arXiv:2502.16982v1 作者元数据](https://arxiv.org/abs/2502.16982v1)；论文标题与本节点或对应原文归档核对一致。机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

**用两大工程技巧把博客提出的 Muon 推到 LLM 规模，并以 Moonlight MoE 与 scaling law 证明相对 AdamW 约 2× 计算效率。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Muon | MomentUm Orthogonalized by Newton–Schulz | 论文验证的矩阵正交化优化器 |
| MoE | Mixture of Experts | Moonlight 16B 采用专家混合 |
| WD | Weight Decay | 规模化训练必备解耦正则 |
| FLOPs | Floating Point Operations | scaling law 比较维度 |
| LLM | Large Language Model | 论文主实验对象 |
| AdamW | Adam with decoupled Weight decay | 主要对照基线 |

## 为什么重要

- **填补规模化空白：** 此前 Muon 强结果集中在小规模 LM 与 speedrun；本文首次系统证明 **Billion 参数** 可训。
- **工程可复现：** 开源 **内存最优、通信高效** 的分布式 Muon；发布 Moonlight **预训练 / 指令微调 / 中间 checkpoint**。
- **Pareto 前沿：** Moonlight 3B/16B（5.7T tokens）在更少 FLOPs 下超越同期模型。

## 核心原理与贡献

| 贡献 | 说明 |
|------|------|
| Weight Decay | 解耦 WD 是 Muon 大模型稳定的必要条件 |
| Per-parameter Update Scale | 按参数形状调节步长，减少超参调优 |
| Scaling law | 计算最优训练下相对 AdamW **~2×** 效率 |
| Moonlight | 3B / 16B MoE，5.7T tokens，Muon 训练 |
| 开源 | 分布式 Muon 实现 + 模型 checkpoint |

## 工程实践与对比

- **落地范围：** 仅用于矩阵型 2D 隐藏层权重；Embedding、LayerNorm 缩放/偏置与 1D 参数仍应搭配 [AdamW](../methods/adamw.md) 混合使用。
- **稳定性约束：** 大模型规模必须开启解耦 Weight Decay 与按参数形状调节的 per-parameter update scale，否则训练易发散。

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 与 Muon 知识脉络的关系

```mermaid
flowchart TD
  blog["Muon 博客<br/>Keller Jordan 2024-12"]
  paper["本论文<br/>arXiv:2502.16982"]
  theory1["谱范数约束<br/>arXiv:2506.15054"]
  theory2["去噪再正交化<br/>arXiv:2606.03899"]
  newton["Newton-Muon<br/>arXiv:2604.01472"]
  method["wiki/methods/muon.md"]

  blog --> paper
  paper --> method
  blog --> theory1
  blog --> theory2
  blog --> newton
  theory1 --> method
  theory2 --> method
  newton --> method
```

**注意：** Muon 的 **原始提出** 是博客（[sources/blogs/muon_keller_jordan_2024.md](../../sources/blogs/muon_keller_jordan_2024.md)），本论文是 **规模化验证** 而非算法首发。

## 核心信息

| 字段 | 内容 |
|------|------|
| 机构 | 月之暗面（Moonshot AI） |
| arXiv | [2502.16982](https://arxiv.org/abs/2502.16982) |
| 模型 | Moonlight 3B / 16B MoE |
| 训练数据 | 5.7T tokens |
| 对照 | AdamW + scaling law |

## 实验与评测

- Scaling law：相对 AdamW 约 **2×** 计算效率（compute-optimal training）。
- Moonlight 3B/16B MoE（5.7T tokens）刷新 Pareto 前沿。
- 对照基线：AdamW + 同等数据与算力预算。

## 对比

| 维度 | AdamW | Muon（本论文验证） |
|------|-------|-------------------|
| 参数范围 | 全部 | 主要 2D 隐藏层 + AdamW 混用 |
| 规模化 | 成熟基线 | 需 WD + per-param scale |
| 效率 | 基线 | ~2× FLOPs 效率（scaling law） |

## 结论

**这篇论文的贡献不是提出 Muon，而是证明它在 Billion 规模上「开箱可训」：两个工程约束——解耦 Weight Decay 与 per-parameter update scale——把一个博客级优化器推进了 LLM 预训练主线。**

- 真正起作用的是配置而非算法变体：解耦 WD 是大模型稳定的必要条件，按参数形状调节步长则把超参搜索成本压了下来。
- 效率结论有明确口径——compute-optimal 训练下相对 [AdamW](../methods/adamw.md) 约 **2×** FLOPs 效率，由 scaling law 与 Moonlight 3B/16B MoE（5.7T tokens）双线支撑。
- 适用边界：Muon 主要覆盖 2D 隐藏层参数，其余仍与 AdamW 混用，不是全参数替换方案。
- 工程落地完整：分布式 Muon 实现（内存最优、通信高效）与预训练 / 指令微调 / 中间 checkpoint 一并开源，这是它影响力大于同期理论工作的直接原因。
- 归属需要说清：算法首发是 Keller Jordan 的博客，本文是规模化验证，引用时不应把两者混为一谈。

## 局限与风险

- 本文验证重点在 LLM 预训练（Moonlight 3B/16B MoE），面向策略微调与小批量强化学习的超参迁移仍需结合具体网络结构单独验证。

## 关联页面

- [Muon（方法页）](../methods/muon.md)
- [AdamW](../methods/adamw.md)
- [Deep Learning Optimizers 对比](../comparisons/deep-learning-optimizers.md)
- [Transformer](../concepts/transformer.md)

## 参考来源

- [Muon Optimizer 论文与理论文献摘录](../../sources/papers/muon_optimizer_primary_refs.md)
- [Muon 原始博客](../../sources/blogs/muon_keller_jordan_2024.md)

## 推荐继续阅读

- [arXiv:2502.16982 全文](https://arxiv.org/abs/2502.16982)
- [Keller Jordan Muon 博客](https://kellerjordan.github.io/posts/muon/)
- [Moonlight 模型与代码](https://github.com/MoonshotAI/Moonlight)
