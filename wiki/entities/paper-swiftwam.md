---
type: entity
project_id: paper-swiftwam
arxiv: "2612.29342"
code: https://github.com/DAGroup-PKU/SwiftWAM
status: complete
updated: 2026-12-19
tags: [robotics, generative-world-models, action-chunking]
summary: "用冻结视觉特征学习紧凑的多跨度未来，动作端只读取最接近执行时刻的计划。"
original: ../../sources/papers/paper-swiftwam.md
sources:
  - ../../sources/papers/paper-swiftwam.md
related:
  - ../methods/generative-world-models.md
  - ../methods/action-chunking.md
---

# SwiftWAM：从零训练的滚动多跨度潜状态世界动作模型 / SwiftWAM: Rolling Multi-Horizon Latent World-Action Models from Scratch for Real-Time Manipulation

## 一句话定义

用冻结视觉特征学习紧凑的多跨度未来，动作端只读取最接近执行时刻的计划。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| IDM | Inverse Dynamics Model | 从状态和近端计划推断动作 |

## 为什么重要

长跨度预测能给当前动作提供任务走向，但不必每个控制周期都从头重算整段，也不必把全部远期槽传给动作头。

## 方法与核心原理

每次滚动去噪同时更新稠密近端槽与稀疏远端槽；逆动力学动作模块读近端计划与腕部等条件、不直接读任务语言。异步版本将规划更新与动作生成错开。

```mermaid
flowchart TD
  N0["图像编码与语言条件"] --> N1
  N1["滚动更新远近潜槽"] --> N2
  N2["近端计划送入逆动力学"] --> N3
  N3["动作块执行及新观测"]
```

## 评测与对比

RoboTwin 2.0 C2R 同轨迹 3D 重渲染配置报告 78.73%，异步版 78.40%；0.85B 配置在无改写增强的 LIBERO-Para 跑到 80.7%。

### 原文补充核对

§4.5 在 COBOT MAGIC 与 24 GB RTX 4090 上报告 TensorRT FP8 优化后的原生策略 30 Hz，120 Hz 是线性插值；请求 p50 7.5 ms、p95 8.7 ms，不等于整机周期。真机四类条件合计 69 次，传送带 9/15、静态递送 14/15、移动手递送 20/32、清理 6/7；试验用不同推理配置，不全是 30 Hz。异步版本用上一周期平移一帧的计划配当前腕部和本体观测，当前世界模型更新在动作发出后进行。

## 工程实践

下面是公开入口的静态调用顺序，不是运行结果。

```mermaid
flowchart TD
  N0["读取相机观测"] --> N1
  N1["编码当前特征"] --> N2
  N2["更新滚动潜槽"] --> N3
  N3["动作模块输出控制块"]
```

## 局限

从零训练指世界动作建模模块，视觉特征提取器冻结而非从零训练；仿真成绩、推理耗时和真机端到端周期应分开比较。

## 关联

- [Generative World Models](../methods/generative-world-models.md)
- [Action Chunking](../methods/action-chunking.md)


## 参考来源与继续阅读

- [作者原文](https://arxiv.org/abs/2612.29342v1) · [核对记录](../../sources/papers/paper-swiftwam.md)
- [固定版本的源码入口](https://github.com/DAGroup-PKU/SwiftWAM/blob/290380e70a74072f8ff342f30addea7c7047852e/swiftwam/policy.py)（静态核对，未执行）
