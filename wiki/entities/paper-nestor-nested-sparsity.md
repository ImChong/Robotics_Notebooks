---
type: entity
project_id: nestor-nested-sparsity
title: "Nestor：面向可扩展预训练与持续学习的嵌套稀疏性"
tags: [paper, transformer, mixture-of-experts, continual-learning, hku, uc-berkeley]
status: complete
updated: 2026-12-01
arxiv: "2610.31818"
project: https://ma-lab-berkeley.github.io/Nestor/
code: https://github.com/Ma-Lab-Berkeley/Nestor
summary: "Nestor 将注意力列路由与列内专家路由层叠，在语言模型预训练、领域适配和长上下文延伸中比较等预算的损失与遗忘。"
sources:
  - ../../sources/papers/nested_sparsity_arxiv_2610_31818.md
  - ../../sources/sites/nestor.md
  - ../../sources/repos/nestor.md
original:
  - ../../sources/papers/nested_sparsity_arxiv_2610_31818.md
related:
  - ../concepts/mixture-of-experts.md
  - ../concepts/transformer.md
  - ../methods/ai-model-serving-inference.md
  - ../methods/ai-model-compression.md
  - ../../roadmap/depth-model-architecture.md
---

# Nestor：面向可扩展预训练与持续学习的嵌套稀疏性

*Nested Sparsity for Scalable Pretraining and Continual Learning*

## 一句话定义

Nestor 把 MoE 的条件计算扩到注意力：每个 token 先选少数注意力列，再在选中列内部路由到少数 MLP 专家。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| MoE | Mixture of Experts | 层内按 token 稀疏选专家 |
| MLP | Multilayer Perceptron | 专家前馈网络 |
| FLOPs | Floating-Point Operations | 作者核算的计算量，不是耗时 |
| DCLM | DataComp for Language Models | 预训练及留出测评语料来源 |
| BF16 | Brain Floating Point 16 | 官方训练快速路径的精度之一 |

## 为什么重要

常规 MoE 只稀疏化前馈参数；长序列中的注意力仍常按完整前缀计算。Nestor 的列路由同时改变 token 使用的参数与可见子序列，并为选中列配置私有专家，令层级分工可以被预训练和迁移实验直接比较。

## 核心原理

- **块级路由：** 每块入口计算 token 的 top-(K_c) 列；同一块的若干层复用选列。每列用独立注意力参数，只看同列已路由的因果前缀，不是固定窗口。在实验中列数为 8，活跃列由首块 3 逐步扩到末块全开。
- **嵌套专家：** 列内私有专家再做 top-(K_e) 选择，另有跨列共享专家。忽略共享池时，每层一个 token 使用 (K_c) 套注意力与 (K_cK_e) 个私有专家。实验模型维护列残差流，并以跨深度 attention residual 汇合；路由负载用无反传偏置平衡。
- **退化关系：** 列数为 1 时退化成常见 MoE，再令专家数为 1 则回到稠密架构。列关系不同于独立逐层的注意力头路由，也不同于只截短 KV 前缀。

```mermaid
flowchart LR
  x["输入 token 序列"] --> r["每块入口 top-k 列路由"]
  r --> a["列内独立因果注意力：同列 token 子序列"]
  a --> e["列内稀疏私有专家及共享专家"]
  e --> y["残差流与深度汇合"]
  y --> n["下一块或语言建模头"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant CLI as nestor.cli
  participant Reg as 预训练实验注册
  participant P as TrainPipeline
  participant T as 训练器
  participant M as SequenceModel
  participant B as Nestor backbone 与 blocks
  CLI->>Reg: 查找实验并生成配置
  CLI->>P: from_config 后 run
  P->>P: 构建数据装载器与模型
  P->>T: 传入模型和数据批次来源
  T->>M: 按训练步调用模型
  M->>B: encode 批次并依次执行块
  B->>B: 每块列路由，层内注意力与专家前馈
  B-->>M: 特征与辅助信息
  M-->>T: 头输出或融合损失所需信息
```

此图只覆盖已读代码的训练入口与前向；不声明已实跑 GPU 或快路径。

## 实验与结果

| 协议 | 作者报告 | 比较边界 |
|---|---|---|
| DCLM 预训练，4k，100M–1B 名义活跃参数，50 token/活跃参数 | 四档都降低留出损失；1B 档 Nestor 2.571、MoE 2.592 nats，存储参数 5.53B vs 5.49B | 匹配该点损失的算力 1.22×（MoE）与 4.1×（dense）是拟合，不是运行时倍数 |
| 四域持续预训练，每域 0.5B token，稀疏模型冻结路由 | 无旧域重放时新域收益相近，旧域损失增量比 MoE 平均低 3%；25% 旧域重放时低 5% | 两个比较均是相对遗忘量；重放在三模型上都减少遗忘，但占用新域 token 预算 |
| 从 4k 单独延伸到 8k/16k/32k/64k | 1B、64k 算术量估算为同尺度 MoE 的 0.821；等 FLOPs 使用额外新文档时留出损失差 −0.058 nats | 等 token 大体维持原优势，等 FLOPs 可增加新或重复数据，不应混为同一消融 |

附录 C.3 在对照中拆开了列路由、专家大小和共享池；作者的结果支持组合设计，不支持把所有收益归给只改注意力的单项替换。§5 的解释基于分层潜结构的简化生成模型与可辨识假设。

## 与其他工作对比

[经典 MoE](../concepts/mixture-of-experts.md)在此主要改变每 token 的前馈网络；固定窗口注意力只裁剪可见上下文。Nestor 使注意力列选择与该列的前馈专家绑定，且可在更深块扩大列覆盖。

## 结论

Nestor 在该论文的语言预训练范围内提供了把注意力和前馈一起做条件计算的实证，但并未证明机器人策略实时性。

- 对比时同时报告总参数、逐 token 活跃参数、训练算术量和留出损失。
- 长上下文分别做等 token、等 FLOPs 与重复/新文档对照。
- 持续学习保留旧域测试，明确路由冻结与重放比例。
- 在目标设备实测调度、负载不均与缓存成本，勿用论文拟合倍数替代。

## 工程实践

先核对 [公开训练实现](../../sources/repos/nestor.md) 的数据预处理、实验注册和快速路径，再决定是否复现；安装依赖、原始语料、验证文件和训练 checkpoint 是独立条件。本次仅做源码静态核对与站点检查。

## 局限与风险

最大实验约 1B 活跃参数，结果以留出交叉熵为主。尚无机器人、控制环或下游后训练评测，未知更大规模的吞吐表现与列路由负载。代码可获取，但固定版本未见明确许可证或可核验的作者权重下载。

## 关联页面

- [Transformer](../concepts/transformer.md)：注意力与前馈残差块的起点。
- [模型服务与推理](../methods/ai-model-serving-inference.md)：区分理论计算量、缓存与实测延迟。
- [模型压缩](../methods/ai-model-compression.md)：区分训练时条件计算与事后剪枝。
- [模型架构纵深](../../roadmap/depth-model-architecture.md)：规模与效率方向。

## 参考来源

- [论文原文归档](../../sources/papers/nested_sparsity_arxiv_2610_31818.md)
- [官方项目与源码核查](../../sources/sites/nestor.md) · [运行入口](../../sources/repos/nestor.md)

## 推荐继续阅读

- [Nestor 项目页](https://ma-lab-berkeley.github.io/Nestor/)
- [Outrageously Large Neural Networks：MoE 早期工作](https://arxiv.org/abs/1701.06538)
