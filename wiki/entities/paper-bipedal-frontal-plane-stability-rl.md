---
type: entity
project_id: bipedal-frontal-plane-stability-rl
tags: [paper, robotics]
status: complete
updated: 2026-12-15
arxiv: "2612.18815"
summary: "让策略根据状态调整摆动腿长度，而保留 Raibert 式侧向落脚控制。"
sources:
  - ../../sources/papers/bipedal-frontal-plane-stability-rl-arxiv-2612-18815.md
original:
  - ../../sources/papers/bipedal-frontal-plane-stability-rl-arxiv-2612-18815.md
related:
  - ../tasks/humanoid-locomotion.md
  - ../methods/whole-body-motion-tracking.md
---

# 双足侧向稳定：用强化学习调节降阶模型 | Reinforcement Learning of Reduced-Order Models for Frontal-Plane Stability of Bipedal Systems

## 一句话定义

让策略根据状态调整摆动腿长度，而保留 Raibert 式侧向落脚控制。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| CMA-ES | Covariance Matrix Adaptation Evolution Strategy | 固定动作轨迹的对照优化法 |

## 为什么重要

固定摆腿轨迹不能根据侧向状态及时调节；将摆腿长度交给策略，仍可保留已知的落脚规律。

## 核心原理

基于主动弹簧负载倒立摆模型评估不同髋部与腿部质量配置，学习摆腿长度参数，并和固定轨迹的 CMA-ES 对照。

```mermaid
flowchart LR
  A["降阶模型与侧向落脚"] --> B
  B["策略调节摆腿长度"] --> C
  C["模拟步态与受扰响应"] --> D
  D["和固定轨迹比较"]
```

## 评测与证据

在 0.5 秒步态周期的评测里，受测模型均可不跌倒行走；受扰表现随模型构型变化。该结果全部来自降阶仿真。

## 与其他工作对比

应在同一步态周期和模型参数下比较固定轨迹、状态反馈和外部推扰，并单列是否跌倒和恢复耗时。

## 工程实践

复核时固定基线配置与评测口径，并给关键成功指标保留原始计数。

本次为论文核对，未验证可运行实现。

## 局限与风险

未验证全阶或实机迁移；摩擦、执行器动态和传感噪声都仍需验证。

## 结论

降阶实验支持反馈摆腿有价值，但还不是全阶人形步态控制方案。

## 关联页面

- [人形机器人运动](../tasks/humanoid-locomotion.md)
- [全身动作跟踪](../methods/whole-body-motion-tracking.md)

## 参考来源

- [一手资料归档](../../sources/papers/bipedal-frontal-plane-stability-rl-arxiv-2612-18815.md)

## 推荐继续阅读

- [论文正文](https://arxiv.org/html/2612.18815v1)
