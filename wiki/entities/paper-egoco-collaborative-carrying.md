---
type: entity
project_id: egoco-collaborative-carrying
tags: [paper, humanoid, loco-manipulation, multi-robot, lidar]
status: complete
updated: 2026-12-10
arxiv: "2612.04361"
project: "https://chloeqxq.github.io/egoco/"
summary: "双 G1 用机载 LiDAR、物体几何与无线提议共识，在没有预建地图或外部动捕的房间搬运长物体。"
original: ../../sources/papers/egoco_collaborative_carrying_arxiv_2612_04361.md
sources:
  - ../../sources/papers/egoco_collaborative_carrying_arxiv_2612_04361.md
related:
  - ../tasks/loco-manipulation.md
  - ../tasks/humanoid-locomotion.md
  - ./paper-pivot-cooperative-humanoid-transport.md
---

# EgoCo：从自视角感知到以物体为中心的双人形协同搬运 | EgoCo: From Egocentric Perception to Object-Centric Collaborative Carrying

## 一句话定义

双 G1 用机载 LiDAR、物体几何与无线提议共识，在没有预建地图或外部动捕的房间搬运长物体。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| LiDAR | Light Detection and Ranging | 激光测距 |
| PPO | Proximal Policy Optimization | 分层策略训练算法 |
| MoCap | Motion Capture | 外部动作捕捉 |

## 为什么重要

两台机器人各自绕开障碍不等于长物体能通过门；统一规划物体路径有助于显式评估占用和转角。

## 核心机制与流程

上层把两台机器人的自视角 LiDAR 观测积累为以搬运物体为中心的占用信息，预测下一物体路点。中层各自从机载状态提出物体运动残差，经无线交换取平均，再以解析运动学转换为各自机身速度与手部偏移。底层跟踪机身与双手目标。训练按底、中、高层逐层进行，下层冻结，上层从特权教师学习并以机载观测形成学生。

```mermaid
flowchart LR
    A["两台 G1 的机载 LiDAR 和本体观测"] --> B["上层选物体路点"]
    B["上层选物体路点"] --> C["中层交换并平均物体运动提议"]
    C["中层交换并平均物体运动提议"] --> D["解析转换为两个机器人目标"]
    D["解析转换为两个机器人目标"] --> E["低层跟踪并更新反馈"]
```

## 工程实践

先按相同箱体和队形记录门框最小净空、箱体偏摆、两侧负荷和消息时延，不用到达终点这一项替代全过程评价。

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 项 | 内容 |
|---|---|
| 机构 | Qixin Xiao、Zhengjie Xu、Ye Li、Haochen Liu、Stella X. Yu；密歇根大学安娜堡分校 |
| 原文 | [arXiv 2612.04361v1](https://arxiv.org/abs/2612.04361v1) |
| 项目 | [官方项目页](https://chloeqxq.github.io/egoco/) |

## 实验与评测

论文报告十种多房间布局的 2,000 条训练路线及独立 500 条仿真验证路线。89.8% 是采用机载观测的学生策略在这 500 条仿真路线的严格成功率，不是真机成功率。真机项目展示双 G1 搬长箱过门和走廊，不用预建地图或外部动捕。

## 方法对比

论文的 AMO 低层替代比较是在相同验证路线下进行。与 PIVOT 的外部感知设置不同，不能拿各自报告的通过率直接排名。

## 结论

把物体运动变成可协商的共同目标，有助于在窄通道中协调两台机器人；实机证据仍是有限场景。

## 局限与工程提示

已知物体几何和初始双机队形，主要验证静态平地、两台机器人，并依赖无线链路。项目与论文提供演示与方法，未核实有公开的 EgoCo 实现、权重或可直接下载的完整路线包。

## 关联页面

- [移动操作](../tasks/loco-manipulation.md)
- [人形机器人行走](../tasks/humanoid-locomotion.md)
- [双人形狭窄空间搬运 PIVOT](./paper-pivot-cooperative-humanoid-transport.md)

## 参考来源

- [原文与官方资源归档](../../sources/papers/egoco_collaborative_carrying_arxiv_2612_04361.md)

## 推荐继续阅读

- [EgoCo 论文及附录](https://arxiv.org/pdf/2612.04361v1)
