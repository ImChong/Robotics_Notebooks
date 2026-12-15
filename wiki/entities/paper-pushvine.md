---
type: entity
project_id: pushvine
tags: [paper, robotics]
status: complete
updated: 2026-12-15
arxiv: "2612.18926"
summary: "在藤蔓机器人仿真中让物体根据接触、质量和摩擦移动，再规划多次推动或回缩。"
code: https://github.com/CoMMALab/PushVine
sources:
  - ../../sources/papers/pushvine-arxiv-2612-18926.md
original:
  - ../../sources/papers/pushvine-arxiv-2612-18926.md
related:
  - ../tasks/manipulation.md
  - ../methods/robot-simulation-integration.md
---

# PushVine：带可移动物体的藤蔓机器人仿真与规划 | Simulation and Planning of Soft Growing Robots with Movable Objects

## 一句话定义

在藤蔓机器人仿真中让物体根据接触、质量和摩擦移动，再规划多次推动或回缩。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| RRT | Rapidly-exploring Random Tree | 用于闭环动力学规划的搜索树 |

## 为什么重要

面向静态环境的导航模型不需要预测箱子被推后的位置和速度，这正是重排任务多出来的状态。

## 核心原理

用冲量式速度接触求解器描述藤蔓及可移动刚体，批量动力学模拟供运动动力学 RRT 扩展；多步场景再使用组合规划。

```mermaid
flowchart LR
  A["藤蔓与物体碰撞建模"] --> B
  B["批量模拟推动与回缩"] --> C
  C["运动动力学搜索"] --> D
  D["验收物体重排"]
```

## 源码运行时序图

以下为公开入口的静态调用路径，不是运行记录。

```mermaid
sequenceDiagram
  participant E as 入口
  participant R as 处理器
  participant O as 输出
  E->>R: run_envs 或 block_puzzle 构造场景
  R->>R: 批量规划器提出树边和控制候选
  R->>R: dvsim 按步解接触速度 QP
  R-->>O: 返回推进结果给搜索并输出计划
```

## 评测与证据

实验报告藤蔓误差 16–18 mm、方块误差 15–38 mm；规划器在 15 个仿真问题上展示，另有 puzzle 5b 真机执行，不能将其写成 15 项均真机。

## 与其他工作对比

先用独立推动数据校准摩擦、质量和接触误差，再测整段多次推动；区分瞬时几何吻合和计划最终可执行性。

## 工程实践

复核时固定基线配置与评测口径，并给关键成功指标保留原始计数。

仓库包含 dvsim、xnew_rrt、场景、物理参数和论文产物。本次未运行代码。

## 局限与风险

当前真机验证使用无主动致动的藤蔓；翻卷生长尖端的接触模型仍待改进。

## 结论

接触仿真可驱动多次推动规划，但评估必须区分仿真求解与真实执行。

## 关联页面

- [机器人操作](../tasks/manipulation.md)
- [机器人仿真集成](../methods/robot-simulation-integration.md)

## 参考来源

- [一手资料归档](../../sources/papers/pushvine-arxiv-2612-18926.md)

## 推荐继续阅读

- [论文正文](https://arxiv.org/html/2612.18926v1)
- [代码快照](https://github.com/CoMMALab/PushVine/tree/3351f906bab477058d6e2b0493464bac982b967b)
