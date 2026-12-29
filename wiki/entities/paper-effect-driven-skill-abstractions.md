---
type: entity
project_id: effect-driven-skill-abstractions
arxiv: "2611.33229"
tags: [paper, robotics]
status: complete
updated: 2026-11-30
summary: "动作片段按可区分的状态效果量化为离散技能，再由底层控制器执行。"
project: https://burcukilic.github.io/projects/effect-driven-skill-abstractions/
original:
  - ../../sources/papers/effect-driven-skill-abstractions_arxiv_2611_33229.md
sources:
  - ../../sources/papers/effect-driven-skill-abstractions_arxiv_2611_33229.md
related:
  - ../methods/hierarchical-reinforcement-learning.md
  - ../tasks/manipulation.md
  - ./paper-wormhole-instruction-black-hole.md
  - ../../roadmap/depth-imitation-learning.md
---

# 按状态变化划分离线强化学习技能 / Effect-Driven Skill Abstractions for Offline Reinforcement Learning

## 一句话定义

动作片段按可区分的状态效果量化为离散技能，再由底层控制器执行。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| RL | Reinforcement Learning | 强化学习 |
| FSQ | Finite Scalar Quantization | 有限标量量化 |
| VQ | Vector Quantization | 向量量化 |
| IQL | Implicit Q-Learning | 隐式 Q 学习 |

## 核心信息

- **作者／机构：** Burcu Kılıç 等；博阿齐奇大学、因斯布鲁克大学、中东技术大学
- **提交／版本：** 11 月 24 日；[arXiv:2611.33229v1](https://arxiv.org/abs/2611.33229v1)
- **公开实现：** 公开项目页可访问；论文提到基于 OGBench 的实验代码，本次未核实本文专用可运行仓库。

## 为什么重要

动作重建好的代码未必能区分同一个状态下可到达的不同结果。

## 核心原理

1. 动作片段经时序 CNN 与 FSQ 得到技能码，主方法的量化器不输入状态；状态条件化解码预测。状态任务预测目标相关未来特征，视觉 AntMaze/Scene 重建未来图像。
2. 第二阶段训练低层控制器，以当前观测和技能码输出单步动作；部署固定同一技能码 L 步但逐步更新观测，不再调用第一阶段编码、预测网络。
3. 将目标条件离线 RL 的连续动作头改为离散技能选择，对照全状态重建和连续基线。

## 流程总览

```mermaid
flowchart LR
  A["离线状态与动作片段"] --> B
  B["量化技能码"] --> C
  C["预测后续状态"] --> D
  D["训练底层解码与高层离线策略"] --> E
  E["执行连续动作"]
```

## 源码运行时序图

不适用。公开项目页可访问；论文提到基于 OGBench 的实验代码，本次未核实本文专用可运行仓库。

## 实验与评测

在 OGBench 导航和操作、D4RL Kitchen 与 Push-T 中比较 D-GCIQL、D-QRL 等；论文消融码本长度、分块步数、状态输入及对照的归一化码本困惑度。

## 结论

动作片段按可区分的状态效果量化为离散技能，再由底层控制器执行。

- 同一数据和评测预算下同时比较长时成功率、技能覆盖、码本塌缩与低层执行误差。
- Wormhole 运行时选可达入口；这里学习数据集里可复用的动作片段代码，供目标条件离线策略选择。
- 依赖离线数据覆盖与状态表示，效果监督无法凭空产生未见可达状态；状态可观测假设比图像部署强。

## 与其他工作对比

- [Wormhole](paper-wormhole-instruction-black-hole.md)：Wormhole 运行时选可达入口；这里学习数据集里可复用的动作片段代码，供目标条件离线策略选择。

## 工程实践

同一数据和评测预算下同时比较长时成功率、技能覆盖、码本塌缩与低层执行误差。

## 局限与风险

依赖离线数据覆盖与状态表示，效果监督无法凭空产生未见可达状态；状态可观测假设比图像部署强。

## 关联页面

- [Skill（机器人技能）](../concepts/skill.md) — 将技能码、底层策略和可观测状态效果对应起来。
- [方法背景](../methods/hierarchical-reinforcement-learning.md)
- [相关任务](../tasks/manipulation.md)
- [学习路线 Stage 4](../../roadmap/depth-imitation-learning.md)

## 参考来源

- [原文核验与版本归档](../../sources/papers/effect-driven-skill-abstractions_arxiv_2611_33229.md)


## 推荐继续阅读

- [原文入口](https://arxiv.org/abs/2611.33229v1) · [PDF](https://arxiv.org/pdf/2611.33229v1) · [HTML](https://arxiv.org/html/2611.33229v1)
- [作者提供的入口](https://burcukilic.github.io/projects/effect-driven-skill-abstractions/)
