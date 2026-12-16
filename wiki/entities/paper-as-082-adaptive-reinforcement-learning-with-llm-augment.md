---
type: entity
tags: [paper, curated-index, awesome-sim2real, longchao-sim2real]
status: complete
updated: 2026-12-15
venue: "TechRxiv 2023"
project_id: alex-place-llm-augmented-reward
doi: "10.36227/techrxiv.24708198.v1"
summary: "双层优化学习 LLM 辅助奖励的权重和校正，以主任务回报检验策略，验证范围为 CartPole 与 Crafter。"
related:
  - ../entities/awesome-sim2real.md
  - ../overview/lc-awesome-sim2real-technology-map.md
  - ../concepts/sim2real.md
  - ../methods/reinforcement-learning.md
  - ../tasks/locomotion.md
  - ../tasks/manipulation.md
sources:
  - ../../sources/papers/lc_awesome_sim2real_noarxiv_082_adaptive-reinforcement-learning-with-llm.md
  - ../../sources/papers/lc_awesome_sim2real_catalog.md
  - ../../sources/repos/awesome-sim2real.md

original:
  - ../../sources/papers/lc_awesome_sim2real_noarxiv_082_adaptive-reinforcement-learning-with-llm.md
---

# Adaptive Reinforcement Learning with LLM-augmented Reward Functions

## 一句话定义

Alex Place 用任务主奖励作为外层目标，学习如何校正 LLM 提供的辅助奖励，再以内层更新策略。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| LLM | Large Language Model | 生成可转为辅助奖励的建议 |
| RL | Reinforcement Learning | 优化策略的交互学习方法 |
| PPO | Proximal Policy Optimization | Crafter 实验中的对比方法 |
| RND | Random Network Distillation | 用新颖性提供内在奖励的基线 |

## 为什么重要

直接叠加提示模型建议可能改变策略追逐的目标。把任务得分作为外层评价，使辅助信号的权重可随环境反馈调整。AwesomeSim2Real 将该文列为第 082 项。

## 核心机制

辅助模型学习状态动作相关的建议系数及残差项。内层以由它们塑形后的奖励训练策略；外层看策略在主奖励上的回报并修正辅助模型。作者给出隐式梯度估计，通过策略梯度和二阶项近似处理内层解的依赖。

```mermaid
flowchart LR
  obs["环境状态与任务描述"] --> llm["LLM 建议及其标量评分"]
  llm --> shape["可学习的辅助奖励与校正项"]
  shape --> inner["内层策略更新"]
  inner --> outer["按主任务回报进行外层更新"]
  outer --> shape
```

## 评测与结果

- 图 1 的离散与连续 CartPole 比较有害、随机辅助奖励下的回报趋势；本文与 BIPARS 在作者试验中都表现出一定适应性。
- 图 2 的 Crafter 从语言目标构建辅助信号，对照 ELLM、RND、APT 和 PPO，并展示不同任务完成曲线与种子间变动。

## 与其他工作对比

- **vs 直接叠加 LLM 奖励 / ELLM**：直接将语言模型建议作为固定塑形奖励可能诱发奖励偏移；本文通过外层主任务回报动态调节辅助奖励权重与残差，在 Crafter 中与 ELLM 等方法对照任务完成曲线。
- **vs 无语义内在探索奖励（RND / APT）与无辅助基线（PPO）**：RND、APT 依赖新颖性或熵驱动探索，不利用任务语言目标；作者在 Crafter 中将四者置于同一主任务回报口径下比较。
- **vs BIPARS**：同属双层奖励自适应路线，在 CartPole 有害与随机辅助奖励试验中均展现出对误导信号的抑制与适应能力。

## 结论

这篇预印本表明，在低维控制和二维游戏里，外层主任务回报可以用来调节语言建议对学习的影响。

- 比较时固定主任务回报，另报辅助信号产生方式。
- 同时对照有帮助、随机和有害的辅助信息。
- 实验只验证给定模拟环境与训练设置，不能推广到真机迁移或任意辅助奖励。

## 源码运行时序图

**不适用**。作者稿未给出官方可运行源码入口。

## 工程实践与局限

应同时记录任务得分和辅助奖励，观察内层近似求解、隐式梯度估计与采样预算如何影响结果。该稿未给出来自真实机器人部署的评估。

## 关联页面

- [强化学习](../methods/reinforcement-learning.md) — 延伸阅读，理解策略优化、奖励与部署时延问题。
- 列表实体：[AwesomeSim2Real](../entities/awesome-sim2real.md)
- 技术地图：[AwesomeSim2Real 技术地图](../overview/lc-awesome-sim2real-technology-map.md)
- 方法/任务：[sim2real.md](../concepts/sim2real.md)、[locomotion.md](../tasks/locomotion.md)

## 参考来源

- [`sources/papers/lc_awesome_sim2real_noarxiv_082_adaptive-reinforcement-learning-with-llm.md`](../../sources/papers/lc_awesome_sim2real_noarxiv_082_adaptive-reinforcement-learning-with-llm.md) — 公开作者稿与策展坐标
- [`sources/papers/lc_awesome_sim2real_catalog.md`](../../sources/papers/lc_awesome_sim2real_catalog.md) — 列表总表
- [`sources/repos/awesome-sim2real.md`](../../sources/repos/awesome-sim2real.md)
- 论文：<https://www.techrxiv.org/users/707008/articles/692063-adaptive-reinforcement-learning-with-llm-augmented-reward-functions>

## 推荐继续阅读

- [AwesomeSim2Real 仓库](https://github.com/LongchaoDa/AwesomeSim2Real)
- [原文](https://www.techrxiv.org/users/707008/articles/692063-adaptive-reinforcement-learning-with-llm-augmented-reward-functions)
