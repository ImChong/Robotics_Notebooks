---
type: entity
project_id: humanoid-ride-skill-retaining-rl
tags: [paper, humanoid, locomotion, reinforcement-learning]
status: complete
updated: 2026-12-14
arxiv: "2612.14151"
project: https://aliarb.github.io/humanoid-ride/
summary: "人形机器人通过倾身和扭胯骑行，作者将旧技能保留写成逐级认证问题，并在仿真中检验残差控制的特例。"
sources:
  - ../../sources/papers/humanoid-ride-arxiv-2612-14151.md
original:
  - ../../sources/papers/humanoid-ride-arxiv-2612-14151.md
related:
  - ../methods/residual-policy-learning.md
  - ../tasks/humanoid-locomotion.md
---

# 从骑行手册到熟练骑行：人形机器人在自平衡轮上的技能保持强化学习 / From a Rider's Manual to Riding Like a Pro: Skill-Retaining Reinforcement Learning for a Humanoid on a Self-Balancing Wheel

## 一句话定义

人形机器人不直接向独轮车发指令，而用倾身和扭胯影响车体；规则先验提供起点，残差策略学习何时、以多大幅度修正。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| PPO | Proximal Policy Optimization | 仿真实验使用的策略优化算法 |
| RL | Reinforcement Learning | 强化学习，用于训练骑手的残差策略 |

## 为什么重要

学习一个新任务之后，旧任务可能退化。论文把逐项保留旧技能写成可检验条件，而不是用所有任务的平均奖励掩盖退化。

## 核心原理

把骑行规则拆成目标、失败条件、允许的倾斜范围和动作方向约束。框架以规则先验为起点，分级放开残差控制权；理论认证用新回合对早期技能逐项检查成功率下限与跌倒率上限。概率保证以测试分布、样本和筛选程序满足论文条件为前提，不是无条件安全承诺。

```mermaid
flowchart LR
  A["骑行手册：目标、失败条件、方向"] --> B["规则先验"]
  B --> C["训练残差，候选策略学习更难技能"]
  C --> D["理论方案：用新回合检验旧技能"]
  D --> E["通过才接受候选检查点"]
  D --> F["未过继续使用原检查点"]
```

## 实验与评测

Aliasghar Arab（纽约大学、纽约市立学院）与 Farshad Khorrami（纽约大学）在 v1 中报告 MuJoCo 单种子实验：单用先验未完成转弯；加入残差后转弯成功率至少 87%，多边形路线成功率 90%。保持骑手权重不变、加上导航层后，留出的迷宫与公园任务中，面朝行进方向的站姿为 17%→91%，侧身站姿为 5%→74%。后续姿态试验中，目标深蹲幅度的四分之一完成 9/10 条多边形路线且未跌倒，二分之一没有通过。

## 工程实践

先用相同骑手对比有无导航层，再分别统计卡住、超时和跌倒。若要验证技能保持，需固定旧任务测试分布、阈值、试验次数与统计口径，在训练之外保留评测回合。

## 与其他工作对比

残差学习解释了为何规则先验之上还能学到转弯；逐级认证则针对升级时的旧技能退化。导航层增益来自换了上层规划，不是骑手重新学会转弯。

## 局限与风险

未运行完整旧技能认证过滤器，也未验证函数保持式网络加深；报告结果不是证书。仿真假设鞋底固定在板面，未做真机实验。限倾斜不等于限速或保证停车距离。没有核实公开训练源码，故仅提供论文流程图。

## 结论

仿真支持残差控制和独立导航层的收益；完整的技能保持保证仍需按论文的认证流程验证。

## 关联页面

- [残差策略学习](../methods/residual-policy-learning.md)
- [人形机器人移动](../tasks/humanoid-locomotion.md)

## 参考来源

- [原文与评测归档](../../sources/papers/humanoid-ride-arxiv-2612-14151.md)

## 推荐继续阅读

- [论文 §III：逐级训练及技能认证](https://arxiv.org/html/2612.14151v1#S3)
- [作者演示：纯先验失败、多边形骑行、姿态实验](https://aliarb.github.io/humanoid-ride/)
