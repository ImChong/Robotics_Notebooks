---
type: entity
project_id: lmcache-kv-cache
tags: [repo, robot-use-agent]
status: complete
updated: 2026-12-15
summary: "管理可复用的 KV 缓存，减少重复读取长图文历史时的预填充开销。"
code: https://github.com/LMCache/LMCache
repository_owner: LMCache
original: ../../sources/repos/lmcache-kv-cache.md
sources:
  - ../../sources/repos/lmcache-kv-cache.md
related:
  - ../methods/robot-agent-harness.md
  - ../methods/ai-model-serving-inference.md
---

# LMCache：跨请求复用大模型前缀缓存 | LMCache

## 一句话定义

管理可复用的 KV 缓存，减少重复读取长图文历史时的预填充开销。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| RL | Reinforcement Learning | 用试验反馈优化策略 |
| KV | Key–Value | 注意力中的可缓存键值状态 |

## 为什么重要

机器人智能体每轮都可能带上过去的图像和动作，训练采样与重复推理开销应分别观察。

## 核心原理

模型推理请求 → 查询缓存中的公共前缀 → 恢复可用 KV → 计算新增 token。

## 工程实践

分别记录每条轨迹的生成、数据搬运与训练开销，或将缓存命中、传输和新 token 计算分开记录。

## 局限与风险

命中率依赖前缀相似度、模型配置和缓存存储；不能把缓存命中率当控制延迟或任务成功率。 本次只静态读官方材料，未复现比较。

## 关联页面

- [机器人智能体外壳](../methods/robot-agent-harness.md)
- [模型推理服务](../methods/ai-model-serving-inference.md)

## 参考来源

- [上游仓库](https://github.com/LMCache/LMCache)
- [核对记录](../../sources/repos/lmcache-kv-cache.md)

## 推荐继续阅读

先看[官方 README](https://github.com/LMCache/LMCache)的组件接口，再对照 [RUA 项目地图](../overview/robot-use-agent-december-2026-map.md)选择复现实验的依赖。
