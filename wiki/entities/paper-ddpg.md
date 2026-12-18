---
type: entity
tags: [robotics, curriculum, manipulation]
status: complete
updated: 2026-12-18
summary: "Actor 直接输出连续动作，Critic 提供梯度；借助回放、噪声探索与慢变目标网络做 off-policy 训练。"
project_id: ddpg
arxiv: "1509.02971"
original:
  - ../../sources/papers/shenlan-course-ddpg.md
sources:
  - ../../sources/papers/shenlan-course-ddpg.md
related:
  - ../methods/reinforcement-learning.md
  - ../methods/td3.md
  - ../overview/shenlan-robot-grasping-manipulation-curriculum.md
---

# DDPG：连续动作的确定性 Actor–Critic / Continuous Control with Deep Reinforcement Learning

## 一句话定义

Actor 直接输出连续动作，Critic 提供梯度；借助回放、噪声探索与慢变目标网络做 off-policy 训练。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| DDPG | Deep Deterministic Policy Gradient | 确定性、离策的连续控制 |

## 为什么重要

作为课程中的具体对照案例，先确认数据与动作定义，再拿对应的评测做横向比较。

## 核心原理


```mermaid
flowchart LR
  N0["经验回放"]
  N1["Critic 贝尔曼更新"]
  N2["Actor 沿 Q 对动作梯度更新"]
  N3["软更新目标网络"]
  N0 --> N1 --> N2 --> N3
```

## 工程实践

原论文连续控制环境的结果不是抓取真机证据；比较时固定探索噪声和评估是否加噪。

## 评测与对比

优先按上述设置理解证据。此处是原文或公开文档的对照笔记，未独立运行代码、仿真或真机。

## 原文核对与使用边界

表 1 报五次运行的平均与最好两列，评估不加探索噪声。MuJoCo 回报按随机为 0、iLQG 为 1 归一；TORCS 用原始量。像素设置叠三帧 RGB，而非单帧。

## 局限与风险

重点核对任务设置、传感输入和执行判据是否与原文相同。

## 结论

对 Q 过估、超参与探索噪声敏感；TD3 在同一家族进一步约束目标。

## 关联页面

- [reinforcement-learning](../methods/reinforcement-learning.md)
- [td3](../methods/td3.md)

## 参考来源

- [一手来源归档与核对范围](../../sources/papers/shenlan-course-ddpg.md)

## 继续阅读

回到[机器人抓取与操作：八章课表](../overview/shenlan-robot-grasping-manipulation-curriculum.md)，比较同一章下的互补方案。
