---
type: entity
project_id: diagnose-before-you-distill
arxiv: "2612.17052"
status: complete
updated: 2026-12-13
tags: [paper, world-model, vla]
original:
  - ../../sources/papers/diagnose_before_you_distill_arxiv_2612_17052.md
sources:
  - ../../sources/papers/diagnose_before_you_distill_arxiv_2612_17052.md
related:
  - ../methods/action-chunking.md
  - ../methods/vla.md
summary: "在改模型权重前先排查减去噪步导致的条件错配、引导强度和噪声端点问题。"
---

# Diagnose Before You Distill：先诊断世界动作模型的少步推理 | Diagnose Before You Distill: Few-Step World-Action Models Without Training

Zihan Su（哈佛大学）。arXiv v1，2026 年 12 月 10 日提交、12 月 11 日列入 cs.RO。

## 一句话定义

在改模型权重前先排查减去噪步导致的条件错配、引导强度和噪声端点问题。

## 英文缩写速查

| 缩写 | 英文全称 | 本文含义 |
|---|---|---|
| WAM | World-Action Model | 联合预见未来与生成动作的模型 |

## 为什么重要

蒸馏提高速度，但如果输入条件被调度器改变，更少的推理步可能是在接受训练时没见过的输入。

## 核心机制

在 LingBot-VA 和 Fast-WAM 的少步推理中定位视频到动作的不同噪声条件、单步过强的无分类器引导和纯噪声端点速度误标，再在推理时修正。

```mermaid
flowchart LR
    A["固定权重"] --> B
    B["分别压缩视频与动作步数"] --> C
    C["定位误差来源并修正"] --> D
    D["闭环仿真对照"]
```

## 实验与评测

四种 WAM 在 RoboTwin 2.0 每个去噪器用两步，平均任务成功率最多下降 2.9 个百分点；单步的随机场景修正后，LingBot-VA 达 88.6%，相对发布配置的推理约快 10.3 倍。

## 与对照方法比较

同批 48 项任务上，修正版比 Flash-WAM 蒸馏学生高 4.6 个百分点；修正也能改善学生，说明两种办法可互补。

## 工程实践与局限

速度是推理对照，不是传感器到执行器的端到端时延。论文引用的公开 WAM 代码不能当作本篇修正方法的独立实现。

## 结论

先尝试固定权重和数据的步数敏感性对照；定位哪个条件分支损失最大后，再决定是否蒸馏。

## 关联页面

- [Action Chunking（动作块输出）](../methods/action-chunking.md)
- [VLA（Vision-Language-Action）](../methods/vla.md)

## 参考来源

- [原文核对归档](../../sources/papers/diagnose_before_you_distill_arxiv_2612_17052.md) · [arXiv v1](https://arxiv.org/abs/2612.17052v1) · [PDF](https://arxiv.org/pdf/2612.17052v1) · [HTML](https://arxiv.org/html/2612.17052v1)

## 推荐继续阅读

先对照表 3、视频条件错配分析与附录 H，再检验本地输入、控制接口及测量口径是否与原文一致。
