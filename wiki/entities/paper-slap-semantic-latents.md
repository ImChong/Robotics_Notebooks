---
type: entity
project_id: slap-semantic-latents
arxiv: "2612.24777"
tags: [paper, robotics, robot-learning]
status: complete
updated: 2026-12-18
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

LIBERO-Plus：SLAP 80.8%，有机器人预训练的 Flex-π Joint 80.9%；作者报告前者所用机器人数据约为后者的 1/50、推理速度约为 2.2 倍。这里的 2.2 倍是速度，不是成功率。在四项真机任务（每项 30 条示范）的另一组对照中，SLAP 在分布内／分布外为 95.0%／87.5%，π0.5 为 85.0%／58.8%。附录 B 的 RoboTwin 给出总成功率 90.0%，不是真机指标。

```mermaid
flowchart LR
    A["当前视觉与任务"] --> B["预训练视频主干"] --> C["一次前向预测未来语义"] --> D["中间层 KV 条件化动作去噪"]
```

## 实验与评测

论文在 LIBERO-Plus 与 Flex-π Joint 比较，报告两倍以上表现、约五十分之一的训练数据口径；真机为每任务 30 条示范的另一组实验，与 π0.5 比较时分布外条件优势更明显。

## 与其他工作对比

在 LIBERO-Plus 强扰动基准（Table 1）上，SLAP 取得 80.8% 总体成功率，优于 Fast-WAM（+10.6 个百分点），并与 Flex-$\pi$（Joint，80.9%）持平；但 OpenVLA（约 97 万条示范）、$\pi_0$（约 1 万小时机器人数据）与 Flex-$\pi$（约 500 小时）均依赖大规模机器人预训练，而 SLAP 未做大规模机器人预训练、机器人数据量约为 Flex-$\pi$ 的 1/50 且推理速度快约 2.2 倍。在四项真机任务（每任务 30 条示范）中，SLAP 分布内/分布外成功率达 95.0%/87.5%，优于 $\pi_{0.5}$ 的 85.0%/58.8%；区别于在后训练阶段继续预测未来像素的 WAM，SLAP 改预测冻结 DINO 语义潜变量，降低了光照与外观干扰。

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
