---
type: entity
tags: [curated-index, physical-ai, awesome-physical-ai, paper, paper]
status: complete
updated: 2026-12-12
arxiv: "2212.07536"
summary: "rollout 与 PPO 相同按策略采样动作；在更新时对均值添加均匀扰动，再给已采样动作计算更新中的概率。它不是每次部署执行动作时加同一个噪声，也不是给采样回报重加权。"
related:
  - ../methods/ppo.md
  - ../methods/policy-optimization.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../concepts/sim2real.md
sources:
  - ../../sources/papers/primary_pai_2212_07536.md
  - ../../sources/papers/pai_awesome_1906_03710_robust-policy-optimization.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
original:
  - ../../sources/papers/primary_pai_2212_07536.md
---

# Robust Policy Optimization · RPO：在 PPO 策略更新中扰动动作分布均值

## 一句话定义

rollout 与 PPO 相同按策略采样动作；在更新时对均值添加均匀扰动，再给已采样动作计算更新中的概率。它不是每次部署执行动作时加同一个噪声，也不是给采样回报重加权。

## 英文缩写速查

| 缩写或术语 | 含义 |
|---|---|
| RPO | Robust Policy Optimization，鲁棒策略优化 |
| PPO | Proximal Policy Optimization，近端策略优化 |

## 为什么重要

对更新的动作分布施加扰动，可以独立于部署采样研究策略是否过早收窄。

## 流程总览

```mermaid
flowchart TD
  A["初始化策略网络参数 θ"] --> B["每轮迭代：用当前策略与环境交互"]
  B --> C["策略输出 μ, σ；动作 a 从标准高斯 N(μ, σ) 采样"]
  C --> D["经验 (s, a, r, s') 存入缓冲区 D"]
  D --> E["对 D 中每个观测 s：重新计算 μ, σ"]
  E --> F["采样 z ~ U(-α, α)，扰动均值 μ' = μ + z"]
  F --> G["用扰动高斯 N(μ', σ) 计算动作对数概率 logp"]
  G --> H["用 logp 与价值函数计算 PPO 损失 Lπ，更新 θ"]
  H --> B
```

图依据：Algorithm 1、DMC 与 Gym 连续控制对照、附录的扰动尺度与超参数。这是论文方法图，不是源码运行时序图。

## 评测与指标

论文比较多套连续控制基准，DMC、Gym、PyBullet 和 Isaac Gym 的各任务结果必须按环境和协议读取；结果整体不能当作真机鲁棒证据。

## 工程实践

锁定 PPO 其他超参数、动作分布与种子，只消融更新端的均值扰动及尺度，再同时报告最终回报和收敛过程。

## 局限与复现状态

本页归档匹配 2212.07536v1；旧路径数字保留作为稳定 ID。CleanRL 的 RPO 是可参考实现，不当作论文实验固定版本。

## 与其他工作对比

普通分布平均回报与强调不利环境的鲁棒目标不同，改善尾部不意味着每个配置平均表现都更好。

## 结论

核对扰动模型、预算和分位数，再做独立部署验证。

## 关联页面

- [PPO（Proximal Policy Optimization）](../methods/ppo.md)
- [Policy Optimization](../methods/policy-optimization.md)
- [Awesome Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md)
- [Sim2Real](../concepts/sim2real.md)

## 参考来源

- [固定版本原文（PDF）](https://arxiv.org/pdf/2212.07536v1)
- [原文核对记录](../../sources/papers/primary_pai_2212_07536.md)
- [pai_awesome_1906_03710_robust-policy-optimization.md](../../sources/papers/pai_awesome_1906_03710_robust-policy-optimization.md)
- [awesome-physical-ai-union-catalog.md](../../sources/repos/awesome-physical-ai-union-catalog.md)
- [awesome-physical-ai-natnew.md](../../sources/repos/awesome-physical-ai-natnew.md)
- [awesome-physical-ai-aichr.md](../../sources/repos/awesome-physical-ai-aichr.md)

## 推荐继续阅读

- [原文摘要及版本记录](https://arxiv.org/abs/2212.07536v1)
- [PPO（Proximal Policy Optimization）](../methods/ppo.md)
- [Policy Optimization](../methods/policy-optimization.md)
