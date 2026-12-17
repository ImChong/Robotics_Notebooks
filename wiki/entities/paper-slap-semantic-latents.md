---
type: entity
arxiv: "2612.24777"
tags: [paper, robotics, robot-learning]
status: complete
updated: 2026-12-17
original:
  - ../../sources/papers/slap-semantic-latents-arxiv-2612-24777.md
sources:
  - ../../sources/papers/slap-semantic-latents-arxiv-2612-24777.md
related:
  - ../methods/generative-world-models.md
  - ../methods/robot-learning-data-pipelines.md
summary: "用一次前向预测未来的语义特征，从中间层读取动作去噪条件。"
---

# SLAP：预测语义潜变量的世界动作模型 | Predicting Semantic Latents for Robust and Efficient World-Action Models

## 一句话定义

用一次前向预测未来的语义特征，从中间层读取动作去噪条件。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| WAM | World Action Model | 世界动作模型 |
| KV | Key–Value | 注意力的键和值 |
| OOD | Out of Distribution | 分布外条件 |

## 为什么重要

部署时生成完整视频会消耗推理预算；对操控有用的未来语义未必需要逐像素重建。

## 核心机制

从视频预训练初始化；后训练用一次前向回归未来的 DINO 语义特征，动作专家读取主干中间层 KV 来去噪动作。它不是将预测像素视频交给另一个规划器。

```mermaid
flowchart LR
    A["当前视觉与任务"] --> B["预训练视频主干"] --> C["一次前向预测未来语义"] --> D["中间层 KV 条件化动作去噪"]
```

## 实验与评测

论文在 LIBERO-Plus 与 Flex-π Joint 比较，报告两倍以上表现、约五十分之一的训练数据口径；真机为每任务 30 条示范的另一组实验，与 π0.5 比较时分布外条件优势更明显。

## 工程实践

报告端到端闭环时延时把视觉主干、动作去噪和通信分开，勿把一次视觉前向误记为整个控制周期。

## 局限与风险

未在本次运行模型。数据效率比较只对论文所用配置成立，不能外推到所有 WAM 或现场节拍。

## 结论

用一次前向预测未来的语义特征，从中间层读取动作去噪条件。 选型时以论文给定的任务、协议与证据范围为准。

## 关联页面

- [generative-world-models](../methods/generative-world-models.md)
- [robot-learning-data-pipelines](../methods/robot-learning-data-pipelines.md)

## 参考来源

- [原文与核查记录](../../sources/papers/slap-semantic-latents-arxiv-2612-24777.md)
- [arXiv v1](https://arxiv.org/abs/2612.24777v1) · [PDF](https://arxiv.org/pdf/2612.24777v1)

## 推荐继续阅读

- [generative-world-models](../methods/generative-world-models.md)：对照如何设计或选择实验。
- [robot-learning-data-pipelines](../methods/robot-learning-data-pipelines.md)：对照方法的邻近技术。
