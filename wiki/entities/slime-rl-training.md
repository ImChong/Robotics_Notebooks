---
type: entity
project_id: slime-rl-training
tags: [repo, robot-use-agent]
status: complete
updated: 2026-12-15
summary: "用 Megatron 更新模型、SGLang 生成轨迹，并允许自定义数据生成、环境和奖励接口。"
code: https://github.com/THUDM/slime
repository_owner: THUDM
original: ../../sources/repos/slime-rl-training.md
sources:
  - ../../sources/repos/slime-rl-training.md
related:
  - ../methods/robot-agent-harness.md
  - ../methods/ai-model-serving-inference.md
---

# slime：大模型强化学习训练框架 | slime RL Training Framework

## 一句话定义

用 Megatron 更新模型、SGLang 生成轨迹，并允许自定义数据生成、环境和奖励接口。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| RL | Reinforcement Learning | 用试验反馈优化策略 |
| KV | Key–Value | 注意力中的可缓存键值状态 |

## 为什么重要

机器人智能体每轮都可能带上过去的图像和动作，训练采样与重复推理开销应分别观察。

## 核心原理

任务与策略快照 → SGLang 生成 → 奖励与数据缓冲 → Megatron 更新模型。

## 工程实践

分别记录每条轨迹的生成、数据搬运与训练开销，或将缓存命中、传输和新 token 计算分开记录。

## 局限与风险

它是训练框架，不是机器人控制器；环境、奖励和动作约定由使用者配置。 本次只静态读官方材料，未复现比较。

## 关联页面

- [机器人智能体外壳](../methods/robot-agent-harness.md)
- [模型推理服务](../methods/ai-model-serving-inference.md)

## 参考来源

- [上游仓库](https://github.com/THUDM/slime)
- [核对记录](../../sources/repos/slime-rl-training.md)

## 推荐继续阅读

先看[官方 README](https://github.com/THUDM/slime)的组件接口，再对照 [RUA 项目地图](../overview/robot-use-agent-december-2026-map.md)选择复现实验的依赖。
