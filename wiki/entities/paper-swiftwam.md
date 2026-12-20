---
type: entity
project_id: paper-swiftwam
arxiv: "2612.29342"
code: https://github.com/DAGroup-PKU/SwiftWAM
status: complete
updated: 2026-12-20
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
| WAM | World Action Model | 联合预测未来并生成动作的模型 |
| FP8 | 8-bit Floating Point | 论文用来加速真机推理的八位浮点格式 |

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

## 结论

**滚动潜状态让动作模块复用最近的短期计划，异步部署时应同时核对计划时序和真实控制频率。**

1. 按控制步对齐上一轮计划与当前腕部、本体观测。论文异步版将计划平移一帧，并在发出本轮动作之后更新世界模型。
2. 分开记录请求延迟、策略刷新频率和插值后的执行频率。本文 30 Hz 与 120 Hz 分别对应后两项，需连同硬件与执行步数解读。
3. 同步和异步策略可以在同一仿真配置下比较。真机评测应按任务和推理配置列出试验次数，保留运动目标和静态目标的差异。

## 工程实践

接入自己的控制循环时，每次按 `exec` 执行返回动作块的前几步，取回当前相机和本体观测后再请求新动作。

## 源码运行时序图

下图静态核对了 README 的同步 `Policy.step` 示例。环境执行由示例外部的 `env_step` 提供。[推理示例](https://github.com/DAGroup-PKU/SwiftWAM/blob/290380e70a74072f8ff342f30addea7c7047852e/README.md) · [策略实现](https://github.com/DAGroup-PKU/SwiftWAM/blob/290380e70a74072f8ff342f30addea7c7047852e/swiftwam/policy.py)

```mermaid
sequenceDiagram
  participant Control as README 控制循环
  participant Policy as swiftwam.policy.Policy
  participant Roll as Policy.rolling
  participant IDM as 逆动力学动作网络
  Control->>Policy: text_row 编码任务指令
  loop 每次决策
    Control->>Policy: step 提交观测和本体状态
    Policy->>Policy: 编码帧并更新观测历史
    Policy->>Roll: 从历史和指令滚动更新潜槽
    Roll-->>Policy: 返回当前计划
    Policy->>IDM: 以近端计划和观测历史预测动作
    IDM-->>Policy: 返回动作块
    Policy-->>Control: 解码并返回动作数组
    Control->>Control: 执行前 exec 步并读新观测
  end
```

## 局限

从零训练指世界动作建模模块，视觉特征提取器冻结而非从零训练；仿真成绩、推理耗时和真机端到端周期应分开比较。

## 关联页面

- [Generative World Models](../methods/generative-world-models.md)
- [Action Chunking](../methods/action-chunking.md)

## 参考来源

- [原文与源码核对记录](../../sources/papers/paper-swiftwam.md)

## 推荐继续阅读

- 对照图 2 的计划时序与 §4.5 的真机延迟和频率口径。[作者原文 v1](https://arxiv.org/abs/2612.29342v1)
