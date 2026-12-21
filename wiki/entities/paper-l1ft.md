---
type: entity
status: complete
project_id: paper-l1ft
updated: 2026-12-18
arxiv: '2612.27170'
venue: arXiv
tags: [paper, robotics, manipulation]
summary: "从预训练 WAM 出发，以示范动作块的 L1 损失监督一次去噪；保留原模型架构、任务条件和非动作训练目标。"
sources:
  - ../../sources/papers/paper-l1ft.md
original:
  - ../../sources/papers/paper-l1ft.md
related:
  - ../methods/diffusion-policy.md
  - ../methods/generative-world-models.md
  - ../tasks/manipulation.md
---

# L1FT：世界动作模型的单步动作预测 | You Only Denoise Once

## 一句话定义

从预训练 WAM 出发，以示范动作块的 L1 损失监督一次去噪；保留原模型架构、任务条件和非动作训练目标。

## 英文缩写速查

| 缩写 | 含义 | 阅读提示 |
| --- | --- | --- |
| WAM | 世界动作模型 | 动作输出与视觉世界建模的组合 |

## 为什么重要

把动作侧去噪步数作为独立变量，避免把更快出图误报成更快出动作。

## 核心机制与方法

```mermaid
flowchart LR
    A["预训练 WAM"] --> B["一步动作去噪微调"]
    B --> C["动作块"]
```

## 工程实践与评测

团队：UC San Diego、Adobe 等。原生单步截断不是微调。RoboTwin 2.0 上，与原生单步相比三个模型分别高 22.2、57.4、24.6 个百分点；与原多步策略相比报告推理加速 3.3–4.3 倍。

## 局限与对比边界

硬件加速组合 15.6–24.4 倍不含 I/O，不等于传感到电机加速；FastWAM 真机动态抓取结果也不是其它模型的真机验证。


## 关联

- [相关方法](../methods/diffusion-policy.md) · [操作任务](../tasks/manipulation.md)

## 参考来源

- [一手资料归档](../../sources/papers/paper-l1ft.md)

## 结论与继续阅读

优先在原文对照方法图、主结果表和对应实验条件。 本条未验证可运行实现。
