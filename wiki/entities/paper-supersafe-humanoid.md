---
type: entity
project_id: supersafe-humanoid
arxiv: "2612.22962"
project: https://supersafe-humanoid.github.io/
tags: [paper, whole-body-control]
status: complete
updated: 2026-12-16
original:
  - ../../sources/papers/supersafe-humanoid-arxiv-2612-22962.md
sources:
  - ../../sources/papers/supersafe-humanoid-arxiv-2612-22962.md
related:
  - ../methods/whole-body-motion-tracking.md
  - ../tasks/loco-manipulation.md
summary: "训练把跟踪任务和障碍约束写入预算条件优化，并由有特权状态的教师给预算目标；部署学生只读部分观测。候选安全集预测是否存在可行预算，不是电机级保护器。"
---

# 用约束强化学习训练人形安全跟踪 | SuperSafe: Safe Humanoid Whole-Body Control via Constrained Reinforcement Learning

## 一句话定义

训练把跟踪任务和障碍约束写入预算条件优化，并由有特权状态的教师给预算目标；部署学生只读部分观测。

## 英文缩写速查

- **RL**（Reinforcement Learning）：强化学习。

## 为什么重要

只看跟踪误差会忽略避障需求，只看避障也可能牺牲参考动作。

## 核心机制

训练把跟踪任务和障碍约束写入预算条件优化，并由有特权状态的教师给预算目标；部署学生只读部分观测。候选安全集预测是否存在可行预算，不是电机级保护器。

```mermaid
flowchart LR
    A["跟踪参考与障碍约束"] --> B
    B["在可微世界模型内训练预算条件策略"] --> C
    C["从部分观测估计预算"] --> D
    D["执行跟踪与避障"]
```

## 实验与评测

§VI：G1 用 40 段 LAFAN1 训练，测试仿真及真机避障。仿真候选集内仍有 8.53%（球）与 12.04%（地面杆）碰撞，集外为 59.44% 与 60.16%；不是零失效。

## 与其他工作对比

与 ResSafe 的冻结跟踪器外叠残差相比，这里直接优化约束下的跟踪策略。候选集合受模型误差和随机化影响，不能作为整机认证。

## 工程实践

演示里有全身动作和动态障碍，不代表公布了一个通用的「期望接触开关」。论文中的预算指可接受的跟踪误差，用来在跟踪与避障间折中；候选安全集是模型估计，不能替代现场保护。

分别记录跟踪、避障与候选安全集内的失效，不能拿总平均覆盖最坏工况。

## 局限

试验障碍模型和传感条件有限；候选集合有非零碰撞，不能取代外部保护。

## 结论

训练把跟踪任务和障碍约束写入预算条件优化，并由有特权状态的教师给预算目标；部署学生只读部分观测。

## 推荐继续阅读

复查§VI-B–D、表 IV 和 §VII。区分数据、算法、评测协议和可复现材料，不将作者数字视为本地实测。

## 关联页面

- [方法入口](../methods/whole-body-motion-tracking.md)
- [应用与验证](../tasks/loco-manipulation.md)

## 参考来源

- [一手原文](https://arxiv.org/html/2612.22962v1) · [作者项目页](https://supersafe-humanoid.github.io/)
- [核查归档](../../sources/papers/supersafe-humanoid-arxiv-2612-22962.md)
