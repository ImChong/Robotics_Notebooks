---
type: entity
project_id: mora-world
tags: [world-model, simulation, robot-learning]
status: complete
updated: 2026-12-15
summary: "Morphi 的混合神经仿真项目：物理仿真负责几何与交互，视频世界模型根据几何条件合成策略看到的画面。"
project: https://yfcharm.github.io/MoraWorld/
original: ../../sources/sites/mora-world-morphi.md
sources:
  - ../../sources/sites/mora-world-morphi.md
related:
  - ../methods/robot-simulation-integration.md
  - ../methods/robot-simulation-scene-generation.md
  - ../concepts/functional-taxonomy-world-models.md
---

# MoRA-World：用仿真约束生成机器人视觉观测 | MoRA-World: A World Robots Can Practice In

## 一句话定义

MoRA-World 将物理仿真与视频生成分开：仿真给出动作如何改变场景的几何条件，视频模型生成机器人应该看到的画面。

## 英文缩写速查

| 缩写 | 英文全称 | 意义 |
|---|---|---|
| VR | Virtual Reality | 官方展示用手柄改变输入，观察生成结果 |
| Sim2Real | Simulation to Real | 生成数据或仿真策略需要单独测真机迁移 |

## 为什么重要

大量场景若都靠人工制作高质量视觉资产，成本很高。混合方案尝试让仿真留住几何约束，同时用生成模型扩展外观、背景和视点。视觉逼真本身并不保证动作或接触正确。

## 核心原理

- 项目页称以 MiniMax H3 的 33B 视频模型为基础。条件可以从夹爪轨迹逐步加到机械臂、物体和场景几何；手和夹爪运动用相机坐标表达，页面展示单臂、双臂、人手与移动场景。
- 视角记忆用于相机移开再返回时维持同一场景；蒸馏版本用于低延迟交互展示。不把演示中的画面稳定等同于可证明的长期状态一致性。
- 同一生成环境用于数据扩增和闭环评测：先从示范生成变体，再让策略观察生成画面并行动，真机另行验证。

```mermaid
flowchart LR
  A["机器人动作与相机姿态"] --> B["物理仿真和场景几何"]
  B --> C["可选条件：夹爪、机械臂、物体与场景"]
  C --> D["视频模型合成观测"]
  M["视角记忆"] --> D
  D --> E["策略读图并输出下一步"]
  E --> A
```

## 实验与评测

官方站展示视角返回、分钟级生成、VR 交互和使用真实、生成及混合示范训练的真机对比入口。页面未提供可核实的统一延迟、跨场景成功率或对齐误差表，不从演示估算性能。

## 工程实践

验收时用同一初始状态和动作序列对比物体位姿、接触时序和相机重访下的物体身份；再分别评估视觉质量、闭环策略排序和真机成功率。把外观变化与布局、物理属性变化分开统计。

## 局限与风险

截至本次核查，公开仓固定提交只含 README 与封面，未见可运行源码、权重或独立论文。这是作者项目材料的流程，不是代码运行时序，也未执行训练或真机实验。

## 关联页面

- [机器人仿真集成](../methods/robot-simulation-integration.md)
- [仿真场景生成](../methods/robot-simulation-scene-generation.md)

## 参考来源

- [作者项目页](https://yfcharm.github.io/MoraWorld/)
- [公开仓库](https://github.com/morphi-ai/MoRA-World/tree/f4de40fb32b15100299d9a40f98f435efa1eb129)
- [来源核查记录](../../sources/sites/mora-world-morphi.md)

## 推荐继续阅读

先比较项目页的 Create、Experience、Learn，分清生成条件、交互能力和策略评测。
