---
type: overview
tags: [humanoid-paper-notebooks, paper-index, overview]
status: complete
updated: 2026-12-12
related:
  - ./humanoid-paper-notebooks-index.md
original: ../../sources/sites/rank500-g-436.md
sources:
  - ../../sources/sites/rank500-g-436.md
summary: "Paper Notebooks 分类 02：运动重定向（4 篇深读笔记索引）。"
---

# Paper Notebooks · Motion Retargeting

**Motion Retargeting**（`02_Motion_Retargeting`）是 [Robot Learning Paper Notebooks](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html) 主页面的第 **02** 类。Bridging human motion data and humanoid policies — geometric IK, learned retargeting, and the engineering choices that determine downstream policy quality

## 一句话定义

上游动作重定向目录与本站四项入口的对应。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制基础设施 |
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |

## 本类论文索引

- [Make Tracking Easy](../entities/paper-hrl-stack-02-make-tracking-easy.md) — 见 wiki 实体页
- [OmniRetarget](../entities/holosoma.md) — 见 wiki 实体页
- [ReActor](../methods/reactor-physics-aware-motion-retargeting.md) — [深读笔记](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/02_Motion_Retargeting/ReActor__Reinforcement_Learning_for_Physics-Aware_Motion_Retargeting/ReActor__Reinforcement_Learning_for_Physics-Aware_Motion_Retargeting.html)
- [Retargeting Matters](../entities/paper-hrl-stack-01-retargeting-matters.md) — 见 wiki 实体页

## 架构与路线图

```mermaid
flowchart LR
    HUM["人类动作数据"]
    ENG["工程选型与基线 (Retargeting Matters)"]
    LEARN["神经与物理感知重定向 (Make Tracking Easy / ReActor)"]
    CON["场景与交互约束重定向 (OmniRetarget)"]
    POL["人形全身跟踪与控制策略训练 (决定下游策略质量)"]

    HUM --> ENG
    HUM --> LEARN
    HUM --> CON
    ENG --> POL
    LEARN --> POL
    CON --> POL
```

## 关联页面

- 总索引：[humanoid-paper-notebooks-index.md](./humanoid-paper-notebooks-index.md)
- 笔记主页：<https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html>

## 为什么重要

人类动作数据转入机器人策略时，阅读入口应区分资产、转换方法与跟踪控制。

## 核心原理

按照目录 02 保留论文索引和站内导航，各条方法的实验与原始代码仍在独立节点核对。

## 工程实践

先选择对应的目标本体与任务，再核对每项方法需要的动作数据与约束。

## 局限与风险

该目录没有对四项工作进行统一复现实验。

## 参考来源

- [一手原文核对](../../sources/sites/rank500-g-436.md)。目录快照中 02 是动作重定向，四项分别落入论文实体、方法或关联实现入口。 目录条目数不等于四个站点独立深读页面，更不是四份方法在同一评测下的比较。

- [Robot Learning Paper Notebooks](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html)
- 站点来源归档：[humanoid-robot-learning-paper-notebooks](../../sources/sites/humanoid-robot-learning-paper-notebooks.md)
- 本类论文来源笔记（节选）：[Retargeting Matters](../../sources/papers/humanoid_rl_stack_01_retargeting_matters_general_motion_retargeting_f.md)、[Make Tracking Easy](../../sources/papers/humanoid_rl_stack_02_make_tracking_easy_neural_motion_retargeting_for.md)、[人形 RL 身体系统栈：42 篇论文 source 索引](../../sources/papers/humanoid_rl_stack_42_catalog.md)

## 推荐继续阅读

- [机器人论文阅读笔记总站](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html)
