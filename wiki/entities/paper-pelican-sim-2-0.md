---
type: entity
project_id: paper-pelican-sim-2-0
arxiv: "2612.28983"
project: https://zoushilong1024.github.io/Pelican-Sim2.0/
status: complete
updated: 2026-12-20
tags: [robot-learning, manipulation]
summary: "用同一个视频世界模型预测导航、驾驶、操作和移动操作的视觉后果。它是动作条件下的视频预测，不是输出机器人控制量的策略。"
original: ../../sources/papers/pelican-sim-2-0-arxiv-2612-28983.md
sources:
  - ../../sources/papers/pelican-sim-2-0-arxiv-2612-28983.md
related:
  - ../methods/generative-world-models.md
  - ../methods/embodied-agent-benchmarking.md
---

# Pelican-Sim 2.0：用视频控制统一移动和操作仿真 / Pelican-Sim 2.0: A Unified World Model Simulator for Open-World Embodied Interaction

## 一句话定义

用同一个视频世界模型预测导航、驾驶、操作和移动操作的视觉后果。它是动作条件下的视频预测，不是输出机器人控制量的策略。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| AKM | Agentic Keyframe Memory | 检索相关历史视角 |
| DiT | Diffusion Transformer | 扩散变换器 |
| SV Score | Single-View Score | 单视角下三个物理与交互指标的均值 |

## 为什么重要

移动会改变后续伸手的可达几何。把两种控制放进同一个前向预测，才能考察移动与操作的耦合。

## 方法与核心原理

移动用路点控制视频表达，操作用投影后的手臂和夹爪骨架视频表达。三流 DiT 分别处理 RGB、路点和操作，训练先学视觉动态，再对齐分别提供的控制，最后学习成对控制；AKM 检索历史视角或物体关键帧，为长序列提供参考：每段最多四帧，训练由视觉语言代理维护对象状态记录，HTEWorld 评测则从生成历史直接检索。动作流之间不直接做注意力，通过 RGB 流交换信息；缺少动作标注时，相应流可以不参与。

```mermaid
flowchart LR
  A["初始画面与动作控制"] --> B["RGB、路点及操作三流"] --> C["可选历史关键帧"] --> D["联合去噪"] --> E["未来观测视频"]
```

## 评测与对比

作者报告 HTEWorld EWMScore 64.50，比 WEM（Wan2.2）高 3.02 分；TriWorldBench 三视角一致性 87.68、任务对齐 87.65 均第一，但综合分 69.66、整体第 14，不能把子指标第一写成总榜第一。

## 结论

Pelican-Sim 2.0 的输出是动作条件视频。

- 分别检查场景记忆和动作可控性。
- 区分世界模型分数和策略完成率。
- 不要把仓库占位页当成训练实现。

## 工程实践

对照评测先分开检查路点、夹爪状态和长序列场景一致性，再选少量真实轨迹复核接触和可执行性；不要拿单个视频评分代替三项检查。

## 局限

作为学习型视觉仿真器不强制精确的物理状态转移，也不能保证无碰轨迹可执行。论文说将开放训练代码和权重，上游当前可见仓库不等于已能运行训练；未复现。

## 关联

- [纵深路线](../../roadmap/depth-wam.md)

- [相关方法](../methods/generative-world-models.md)
- [对照方法](../methods/embodied-agent-benchmarking.md)

## 参考来源与继续阅读

- [arXiv v1 全文](https://arxiv.org/html/2612.28983v1) · [作者项目页](https://zoushilong1024.github.io/Pelican-Sim2.0/) · [作者仓库](https://github.com/Open-X-Humanoid/Pelican-Sim2.0) · [原文核对记录](../../sources/papers/pelican-sim-2-0-arxiv-2612-28983.md)。
