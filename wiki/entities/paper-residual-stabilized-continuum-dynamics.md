---
type: entity
project_id: residual-stabilized-continuum-dynamics
arxiv: "2612.28708"
tags: [paper, robotics, simulation]
status: complete
updated: 2026-12-21
summary: "用平面骨架的两条笛卡尔坐标直接预测完整形状，并通过残差衰减控制积分漂移。"
original: ../../sources/papers/residual-stabilized-continuum-dynamics-arxiv-2612-28708.md
sources:
  - ../../sources/papers/residual-stabilized-continuum-dynamics-arxiv-2612-28708.md
related:
  - ../methods/robot-simulation-scene-generation.md
  - ../methods/robot-visual-perception.md
---

# 腱驱平面连续体的残差稳定动力学 / Real-Time Residual-Stabilized Cartesian Backbone Dynamics for Planar Tendon-Driven Continuum Robots

## 一句话定义

用平面骨架的两条笛卡尔坐标直接预测完整形状，并通过残差衰减控制积分漂移。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| GVS | Geometric Variable Strain | 几何变应变参考模型 |
| PDE | Partial Differential Equation | 形状场偏微分方程 |
| EE | Explicit Euler | 显式欧拉对照 |

## 为什么重要

不必把姿态作为额外独立场再还原骨架，可直接为形状观测、大变形状态估计提供预测。

## 核心机制

变分建立两条耦合动力学方程，经 Galerkin–Tau 空间离散；对残差规定衰减并解析微分，显式积分每更新只需求解一次线性系统；支持腱力及腱位移输入。

```mermaid
flowchart LR
  A["平面骨架和腱输入"] --> B["空间离散"]
  B --> C["残差衰减和线性求解"] --> D["更新骨架形状"]
```

## 评测与对比

50 µs 仿真步长下四个用例残差有界，显式欧拉三个出现快速增长；平均 0.0984 ms／次约为 GVS 耗时的 1/12。四个硬件位移输入试验，快速阶跃峰值 4.9%，其余低于 2.4%。

## 工程实践

分别核对数值步长、单步耗时和硬件采样；按阶跃和缓慢运动报告误差而不是只看总体平均。

## 局限与风险

只针对平面骨架；实物实验是给定输入的形状预测，不是空间连续体或闭环任务空间控制验证。

## 结论

不必把姿态作为额外独立场再还原骨架，可直接为形状观测、大变形状态估计提供预测。 分别核对数值步长、单步耗时和硬件采样；按阶跃和缓慢运动报告误差而不是只看总体平均。

## 关联页面

- [机器人仿真场景生成](../methods/robot-simulation-scene-generation.md)：区分场景设计、仿真评测和独立实物验证。
- [机器人视觉感知流程](../methods/robot-visual-perception.md)：区分模型可观察量、参考坐标和仿真真值。

## 参考来源

- [论文原文](https://arxiv.org/html/2612.28708v1)
- [一手材料核对记录](../../sources/papers/residual-stabilized-continuum-dynamics-arxiv-2612-28708.md)

## 推荐继续阅读

- [任务与场景的复现边界](../methods/robot-simulation-scene-generation.md)
