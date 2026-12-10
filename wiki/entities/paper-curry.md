---
type: entity
project_id: curry
arxiv: "2612.06923"
project: https://terryzhang30.github.io/curry/
status: complete
updated: 2026-12-09
tags: [paper, humanoid, loco-manipulation, residual-learning, sim2real]
summary: "在本体感知的全身运动跟踪策略上叠加第一视角深度残差，修正接触时机与动作。"
original: ../../sources/papers/curry_arxiv_2612_06923.md
sources:
  - ../../sources/papers/curry_arxiv_2612_06923.md
related:
  - ../methods/residual-policy-learning.md
  - ../methods/sim2real-transfer-workflow.md
---

# CURRY：用于敏捷全身移动操作的视觉条件残差学习 | CURRY: A Vision-Conditioned Residual Learning Framework for Agile Whole-Body Loco-Manipulation

## 一句话定义

CURRY 不从深度图重学整套 29 自由度全身控制，而是在本体感知基础策略的关节位置动作上加一个视觉残差。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| PPO | Proximal Policy Optimization | 训练基础策略与交互教师 |
| BC | Behavior Cloning | 离线学习同状态下两策略的动作差 |
| PD | Proportional–Derivative | 执行关节目标的底层控制器 |

## 为什么重要

在快速接触中，让视觉只负责纠偏，既保留基础策略的全身协调，又能随物体位置变化调整接触。这是[残差策略学习](../methods/residual-policy-learning.md)的一种实现，不意味着基础策略能独立完成任务或残差获得稳定性保证。

## 核心机制与流程

1. 去掉物体和相机，用参考动作训练本体感知跟踪器；另用仿真物体真值、参考物体轨迹和接触奖励训练教师。
2. 只执行教师动作推进仿真；对教师经过的同一物理状态，同时查询基础策略。保留成功回合，并以教师动作减基础动作作为标签。
3. 用冻结的 DeFM-ResNet18 编码四帧头部深度，与本体状态、当前基础动作一起输入残差网络。深度缺口、随距离变化的噪声与像素丢失在仿真采集时注入。部署逐步预测、相加，转成关节位置目标，再交给 PD；不需要物体真值或教师。

```mermaid
flowchart LR
    A["训练本体跟踪策略"] --> C["同状态查询两策略"]
    B["训练物体感知教师"] --> C
    C --> D["成功轨迹：教师动作减基础动作"]
    D --> E["四帧深度和本体状态监督残差"]
    E --> F["部署：基础动作加残差"]
    F --> G["关节目标与 PD 执行"]
```

## 实验与评测

| 口径 | 箱体抓取放置 | 接球再抛回 | 单手运球 |
|---|---:|---:|---:|
| Isaac Gym，视觉残差 BC（表 II） | 86.0% | 95.5% | 50.5% |
| Isaac Gym，整动作视觉 BC（表 II） | 79.5% | 94.0% | 49.0% |
| MuJoCo，视觉残差 BC（表 III） | 7/10 | 10/10 | 4/10 |
| Unitree G1，论文 §IV-C | 展示成功，未报成功率 | 展示成功，未报成功率 | 作者在 v1 报告未成功部署 |

项目站另列两段真机运球演示，但未提供可与论文五次连续运球判据对照的完整试验记录或成功率。站点视频和论文实验不能互相替代。[论文原文](https://arxiv.org/html/2612.06923v1) · [固定版本项目站 HTML](https://github.com/TerryZhang30/curry/blob/09f480fa4a8d6e994cbb5c615809b535f8964dba/index.html)

## 与其他工作对比

论文将 ResMimic 的显式物体状态残差与本文深度条件残差区分开；本文也不把视觉输出压缩为低频动作块再交给跟踪器。这里的结果是各任务采用同一训练框架，不是一个通用检查点完成三项任务。

## 源码运行时序图

**不适用**：关联仓 `TerryZhang30/curry` 截至本次核查为空仓库（0 文件），尚无公开可执行代码。

## 工程实践

按[仿真到真机流程](../methods/sim2real-transfer-workflow.md)分别核对相机、策略及关节接口：论文报告 D435i 原始深度 640×480、60 FPS，输入模型为 224×224，策略在 G1 机载计算机上以 50 Hz 运行。50 Hz 是策略控制频率，不是相机频率或端到端时延。复核时应分开记录可见性、连续接触判据和实际成功回合数。

## 局限与风险

球离开头部相机视野时，残差网络失去关键反馈。公开仓库为项目站，未核实官方训练、策略权重或 G1 部署入口，因此图为论文流程而非源码时序，没有复跑。

## 结论

这个设置中，残差的明显收益出现在跨模拟器对照；这比把 Isaac Gym 的三个数字当成真机可靠性更有参考价值。

## 关联页面

- [残差策略学习](../methods/residual-policy-learning.md)
- [仿真到真机流程](../methods/sim2real-transfer-workflow.md)

## 参考来源

- [论文全文与发布状态归档](../../sources/papers/curry_arxiv_2612_06923.md)
- [作者项目页](https://terryzhang30.github.io/curry/)

## 推荐继续阅读

- [ResMimic 原文](https://arxiv.org/abs/2510.05070)：对照显式物体状态残差与深度条件残差的输入边界。
- [HumanX 原文](https://arxiv.org/abs/2602.02473)：查看其引用的参考动作与交互轨迹生成方法。
