---
type: entity
project_id: gmrm
arxiv: "2612.28982"
project: https://chaoyuefei.github.io/gmrm/
tags: [paper, robotics, simulation]
status: complete
updated: 2026-12-21
summary: "按可达或任务指定的平移子空间平均反射质量，而不是为每个任务都平均完整三维空间。"
original: ../../sources/papers/gmrm-arxiv-2612-28982.md
sources:
  - ../../sources/papers/gmrm-arxiv-2612-28982.md
related:
  - ../methods/robot-simulation-scene-generation.md
  - ../methods/robot-visual-perception.md
---

# GMRM：子空间感知的广义平均反射质量 / Generalized Mean Reflected Mass for Subspace-Aware Robot Motion and Impact Evaluation

## 一句话定义

按可达或任务指定的平移子空间平均反射质量，而不是为每个任务都平均完整三维空间。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| GMRM | Generalized Mean Reflected Mass | 广义平均反射质量 |
| MRM | Mean Reflected Mass | 全空间平均反射质量 |
| QP | Quadratic Program | 二次规划 |

## 为什么重要

在 Jacobian 秩亏处，未激发的方向会把传统全空间平均推向发散；任务子空间筛掉无关方向。

## 核心机制

把平移逆惯性映射限制到子空间再求方向平均，给出一维与二维的闭式表达；全秩三维时还原旧指标。

```mermaid
flowchart LR
  A["质量矩阵和雅可比"] --> B["投影到任务子空间"]
  B --> C["方向反射质量求平均"] --> D["构型优化及碰撞对照"]
```

## 评测与对比

SCARA 零位翻译 Jacobian 秩 2；GMRM 1.04 kg，旧指标发散。Panda 真机在两个速度条件均保持子空间目标顺序；图 8 每条件 10 次，未单独测反射延迟。

## 工程实践

分别核对任务面的构型、冲击方向与子空间外代价；如果接触方向已知，另报告该方向反射质量。

## 局限与风险

降低一个子空间的指标可能升高其他方向；冲击力还依赖接触与机器人响应，不是认证安全上限。补充网站未成功取回。

## 结论

在 Jacobian 秩亏处，未激发的方向会把传统全空间平均推向发散；任务子空间筛掉无关方向。 分别核对任务面的构型、冲击方向与子空间外代价；如果接触方向已知，另报告该方向反射质量。

## 关联页面

- [机器人仿真场景生成](../methods/robot-simulation-scene-generation.md)：区分场景设计、仿真评测和独立实物验证。
- [机器人视觉感知流程](../methods/robot-visual-perception.md)：区分模型可观察量、参考坐标和仿真真值。

## 参考来源

- [论文原文](https://arxiv.org/html/2612.28982v1)
- [一手材料核对记录](../../sources/papers/gmrm-arxiv-2612-28982.md)

## 推荐继续阅读

- [任务与场景的复现边界](../methods/robot-simulation-scene-generation.md)

## 实验数据

- [同作者 GMRM 数据仓库](https://github.com/chaoyuefei/paper-gmrm-data)提供日志和多种速度条件的实验 CSV，未见完整操作或复现协议。
