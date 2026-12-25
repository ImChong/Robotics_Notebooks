---
type: entity
project_id: khatib-operational-space-formulation-1987
tags: ["paper", "wbc", "operational-space", "force-control", "classic", "hmi-papers"]
status: complete
updated: 2026-12-25
venue: "IEEE Journal of Robotics and Automation RA-3(1), 43–53"
original:
  - ../../sources/papers/khatib-1987-ieee-operational-space-formulation.md
summary: "OSF / Operational Space Formulation（HMI P001）：把运动与力控制直接写在末端任务空间动力学上，再用动态一致映射得到关节力矩，为后续任务优先级与全身控制奠基。"
related:
  - ../concepts/whole-body-control.md
  - ../concepts/hybrid-force-position-control.md
  - ../concepts/hqp.md
  - ./paper-hmi-stack-of-tasks.md
  - ./paper-khatib-sentis-ijhr-2004-whole-body-dynamic-behavior.md
  - ./paper-sentis-khatib-icra-2006-whole-body-control-framework.md
  - ./controlit.md
  - ../entities/humanoid-motion-intelligence.md
sources:
  - ../../sources/papers/khatib-1987-ieee-operational-space-formulation.md
  - ../../sources/papers/hmi_p001_operational-space-formulation.md
  - ../../sources/repos/humanoid-motion-intelligence.md
---

# OSF / Operational Space Formulation（HMI P001）

**OSF / Operational Space Formulation**（*A Unified Approach for Motion and Force Control of Robot Manipulators: The Operational Space Formulation*，1987）收录于具身智能研究室 [论文与项目总索引](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/README.md) **P001**，主分类为 **工程与实机部署**。本页是一手论文的独立详情，HMI 仅保留为策展入口。

## 一句话定义

把运动与力控制直接写在末端任务空间动力学上，再用动态一致映射得到关节力矩，为后续任务优先级与全身控制奠基。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| OSF | Operational Space Formulation | 在任务/操作空间统一表达运动与力控制 |
| WBC | Whole-Body Control | 全身多任务控制，继承操作空间思路 |
| IK | Inverse Kinematics | 由任务空间目标求关节运动 |
| PD | Proportional–Derivative | 常见低层关节/任务跟踪器 |

## 为什么重要

- 机器人关节动力学给出质量矩阵、科氏/离心项、重力和关节力矩之间的关系，末端速度则由雅可比把关节速度映射到任务空间。关键不是简单使用雅可比转置，而是把关节空间惯量也一起映射过去，得到任务空间等效惯量 `Lambda`。这样，期望的任务空间加速度或力可以经过动态一致的映射变成关节力矩；控制器知道机器人沿不同方向“有多重”，而不是把所有方向当成同一种运动学误差。
- 在 HMI 六条技术路线中属于 **工程与实机部署**，补齐「总索引有条目、本库无下钻页」的缺口。
- 与相邻方法对照时，优先看问题设定与接口，而不是只记算法名。

## 核心信息

| 字段 | 内容 |
|------|------|
| HMI ID | P001 |
| 年份 | 1987 |
| 分组 | 工程与实机部署 |
| 开源状态 | 论文公开；未核实作者发布的同一实验源码 |
| 原文 | https://doi.org/10.1109/JRA.1987.1087068 |

## 核心原理

1. 在任务坐标系选取互补的运动和力方向，再把选择作用转换回统一参考系（§II）。接触切向运动与法向维持力不是两个位置目标。
2. 以关节惯量 `A`、操作雅可比 `J` 计算满行秩时的任务惯量 `Λ = (J A⁻¹ Jᵀ)⁻¹`，结合科氏/离心与重力项求任务力，再以 `τ = Jᵀ F` 映射到关节力矩（§§III–VI）。任务惯量用来生成任务力，不是直接映射成关节力矩。
3. 对冗余机构，令 `J̄ = A⁻¹ Jᵀ Λ`。式 (55) 中附加力矩经 `(I − J̄ J)ᵀ` 后不改变末端操作力。§VIII 在奇异邻域只对正交于奇异方向的可控子空间保持操作空间控制，另管奇异方向，不能继续套满秩逆。

```mermaid
flowchart LR
  R["末端运动与力参考"] --> S["任务坐标系选取互补方向"]
  Q["关节状态与动力学"] --> D["任务惯量及动态补偿"]
  S --> F["合成操作空间力"]
  D --> F
  F --> J["雅可比转置映射为关节力矩"]
  N["冗余时投影附加力矩"] --> J
```

## 工程实践

核对选择矩阵所属坐标系和坐标单位。姿态力矩要用动态一致的转置投影，不能把速度零空间直接套给力矩。接触前后要分开记录切换、稳态误差和力响应；§V 的冲击过渡先用速度阻尼耗散能量，其时长取决于冲击速度、执行器力矩与阻尼增益限制。

## 源码运行时序图

未核实作者发布的同一实验源码，以上仅据论文描绘方法流程，不是源码运行时序。

## 实验与评测

§IX 报告 **PUMA 560 实机**用 COSMOS 与腕/指感知做接触、滑动、插入和顺从；在所测高刚度表面碰撞中，法向速度最高 4.0 in/s，论文称未出现反弹。方波力参考的上升时间低于 0.02 s，稳态力误差低于 12%。另报告 NYMPH 实现的低层伺服 200 Hz、高层动力学 100 Hz，不是两个试验的触觉闭环时延。图 4 和图 5 的平面冗余与奇异性示例是仿真，不能算真机实验。

## 局限与风险

动态解耦依赖惯量、几何与动态参数的准确性，且论文明确提到当时关节力矩控制有限。PUMA 单臂结果不是浮动基座或多接触全身稳定性证据。选择矩阵也不替代接触可行性、摩擦锥和驱动极限校验。

## 结论

OSF 把任务运动、接触力和等效动力学放在同一操作空间，再映射到关节。它为后续任务优先控制提供基础，不等同于层级 QP 或完整全身控制器。

## 与其他工作对比

OSF 是任务空间控制的源头。把它与相邻页面对照，能看清它相对经典力控的推进，以及后续框架继承了什么：

| 维度 | 本工作（OSF） | [hybrid-force-position-control](../concepts/hybrid-force-position-control.md) | [Stack of Tasks](./paper-hmi-stack-of-tasks.md) |
|------|---------------|------------------------------------------------------------------------------|-------------------------------------------------|
| 方法族 | 在末端任务空间统一表达运动与力的动力学 | 混合力/位置控制：按方向划分位置环与力环 | 软件化广义逆运动学任务栈 |
| 运动与力如何结合 | 任务空间惯量用于计算操作力，后用雅可比转置映射到关节力矩 | 用选择矩阵把方向划为位置控制或力控制 | 只处理运动学/速度层，不直接管力 |
| 冗余自由度 | 通过动态一致零空间完成次任务，不扰动主任务 | 非核心关注 | 前一任务雅可比零空间内递归堆叠 |
| 关系/取舍 | 为任务优先级与 WBC 奠基；比纯运动学映射多考虑方向惯量 | 两者共享按方向分配运动与力的思路；OSF 进一步建模操作空间动力学 | 继承操作空间思想但落在速度层，接触力控需下游补齐 |

## 关联页面

- [HMI 论文覆盖导读](../queries/hmi-papers-coverage.md)
- [Humanoid Motion Intelligence](./humanoid-motion-intelligence.md)
- [whole-body-control](../concepts/whole-body-control.md)
- [hybrid-force-position-control](../concepts/hybrid-force-position-control.md)
- [hqp](../concepts/hqp.md)
- [paper-hmi-stack-of-tasks](./paper-hmi-stack-of-tasks.md)
- [Computed Torque Control（计算力矩控制，CTC）](../methods/computed-torque-control.md)：操作空间公式（OSF）将关节空间动力学前馈线性化思路推广到末端任务空间惯量与力矩映射。
- [Robotic Manipulation Systems · 机器人操作系统与末端执行器](../methods/robotic-manipulation-systems.md)：OSF 为机器人操作系统提供了在末端任务空间统一表达运动跟踪与接触力控制的基础方法。

## 2026-12-25 基础文献复核

本次重新取得 [Stanford 作者公开扫描件](https://khatib.stanford.edu/publications/pdfs/Khatib_1987_RA.pdf) 11页，SHA-256 与既有逐页 OCR 核对档案完全一致（65d6640de72f2e177c1fd780b3aa81fa142be867304adc74bfdd4cf3535a8547）；沿用该版本核读结果。原论文发表于 IEEE JRA RA-3(1),43–53，DOI 10.1109/JRA.1987.1087068。没有获得当年 COSMOS 或 NYMPH 原实验源代码，现代 OSC 框架不是原实验复现。

## 参考来源

- [作者公开全文与核对记录](../../sources/papers/khatib-1987-ieee-operational-space-formulation.md)

- [sources/papers/hmi_p001_operational-space-formulation.md](../../sources/papers/hmi_p001_operational-space-formulation.md)
- [sources/repos/humanoid-motion-intelligence.md](../../sources/repos/humanoid-motion-intelligence.md)
- [HMI 论文总索引](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/README.md)

## 推荐继续阅读

- [DOI](https://doi.org/10.1109/JRA.1987.1087068)
- [HMI 逐篇解读 P001](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P001.md)
