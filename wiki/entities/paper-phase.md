---
type: entity
project_id: phase
title_en: "PHASE: History-Aware Perception for Memory-Dependent Robot Manipulation"
tags: [robotics, manipulation]
status: complete
updated: 2026-12-18
arxiv: "2612.24579"
project: https://phase-policy.github.io/
original:
  - ../../sources/papers/phase.md
sources:
  - ../../sources/papers/phase.md
related:
  - ../methods/imitation-learning.md
  - ../methods/generative-world-models.md
summary: "用历史视觉缓存区分任务阶段"
---

# PHASE：用历史视觉缓存区分任务阶段

*PHASE: History-Aware Perception for Memory-Dependent Robot Manipulation*

## 一句话定义

冻结辅助编码器将历史写入缓存，然后当前帧读取历史并调制本体视觉 token。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| RGB | Red Green Blue | 摄像机彩色观测 |
| DoF | Degrees of Freedom | 本体可独立控制的自由度 |
| VLA | Vision-Language-Action | 从感知与任务条件到动作的策略类别 |

## 为什么重要

评测应构造当前画面相近但历史不同的配对情形，检查策略是否真的依赖记忆。

## 核心机制

记录历史与当前图像 → 冻结辅助编码器将历史写入缓存 → 当前帧读取历史并调制本体视觉 token → 宿主策略按原目标输出动作。

```mermaid
flowchart LR
  A["记录历史与当前图像"] --> B["冻结辅助编码器将历史写入缓存"]
  B --> C["当前帧读取历史并调制本体视觉 token"]
  C --> D["宿主策略按原目标输出动作"]
```

## 实验与评测

RMBench 中 PHASE-QwenOFT 平均成功率 77.1%；xArm7 四个记忆任务上，X-VLA 20.0%→72.5%。

## 与其他工作对比

在 RMBench（Table 1）上，在不使用额外事件标注或视频世界模型的 VLA 组中，PHASE-QwenOFT 取得 77.1% 平均成功率，高于 MemoryVLA（41.7%）、无历史基线 X-VLA（12.8%）与 $\pi_{0.5}$（10.4%）；将 PHASE 接入 X-VLA（仅增 0.3% 可训练参数）与 OpenWAM 后，RMBench 成功率分别从 12.8% 升至 58.2%、从 26.0% 升至 61.6%。使用额外关键帧/事件标注或视频世界模型的基线（如 BridgeVLA++ 96.0%、SimpleMemVLA 94.0%、LingBot-VA 78.2%）在表中单独分组列出，训练监督口径不同。与需要重训宿主或写入外部文本规划器的记忆方案不同，PHASE 仅单阶段微调调制视觉 token，保持宿主架构不变。

## 源码运行时序图

不适用：目前未核实官方可运行源码入口。

## 工程实践

评测应构造当前画面相近但历史不同的配对情形，检查策略是否真的依赖记忆。未在本地运行训练或机器人评测。

## 局限与风险

缓存不能恢复从未观测到的事件；真机结果限论文所测任务与平台。

## 结论

RMBench 中 PHASE-QwenOFT 平均成功率 77.1%；xArm7 四个记忆任务上，X-VLA 20.0%→72.5%。

## 关联页面

- [相关方法：imitation-learning](../methods/imitation-learning.md)
- [相关方法：generative-world-models](../methods/generative-world-models.md)

## 参考来源

- [一手资料核对记录](../../sources/papers/phase.md)
- [原文](https://arxiv.org/html/2612.24579v1) · [项目页](https://phase-policy.github.io/)

## 推荐继续阅读

- [原始实验与实现细节](https://arxiv.org/html/2612.24579v1)
