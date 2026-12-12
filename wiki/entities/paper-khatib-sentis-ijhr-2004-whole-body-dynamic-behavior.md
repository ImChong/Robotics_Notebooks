---
type: entity
tags: [paper, wbc, humanoid, operational-space, null-space, classic, stanford, priority-control]
status: complete
updated: 2026-11-22
venue: "IJHR 2004"
doi: "10.1142/S0219843604000058"
summary: "IJHR 2004：操作空间下的主任务与姿态子任务动力学解耦，补偿主任务诱导的姿态加速度，可递归处理任务优先级；SAI 仿真验证。"
related:
  - ../concepts/whole-body-control.md
  - ../concepts/null-space-control.md
  - ../concepts/hqp.md
  - ./paper-operational-space-formulation.md
  - ./paper-sentis-khatib-icra-2006-whole-body-control-framework.md
  - ./controlit.md
  - ../overview/hub-wbc.md
sources:
  - ../../sources/papers/khatib_sentis_ijhr_2004_whole_body_dynamic_behavior.md
original:
  - ../../sources/papers/khatib_sentis_ijhr_2004_whole_body_dynamic_behavior.md
---

# Whole-Body Dynamic Behavior and Control of Human-Like Robots（人形机器人的全身动力学行为与控制）

Khatib、Sentis、Park、Warren，IJHR 1(1):29–43，2004。本文针对操作空间控制中一个问题：**主任务可以不受姿态控制干扰，但这不代表姿态子任务也不受主任务运动影响**。

## 一句话定义

用动力学一致投影保住主任务，在剩余姿态空间中对次级任务建模并补偿主任务引起的姿态加速度。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| WBC | Whole-Body Control | 在全身多个自由度之间协调任务 |
| SAI | 原文简称 | 作者用于验证的动力学仿真环境 |

## 为什么重要

纯运动学零空间能描述不改变主任务的关节运动；要控制低优先级行为的动态响应，还要区分姿态空间中真正可控的方向与主任务所诱导的变化。

## 核心原理

§3.1 由任务雅可比和关节空间惯量构造动力学一致广义逆，将力矩拆成主任务与其零空间内的姿态分量。后续对子任务雅可比进行投影，使次级目标在剩余自由度内工作，并补偿主任务在其坐标中诱导的加速度。若目标冲突，次级目标只能在可达方向内完成。

```mermaid
flowchart LR
    A[机器人动力学与任务雅可比] --> B[主任务操作空间动力学]
    B --> C[动力学一致零空间]
    C --> D[子任务动力学与主任务诱导项补偿]
    B --> E[合成广义力矩]
    D --> E
```

## 工程实践

检验解耦时固定主任务，逐渐提高子任务要求并加入冲突目标，同时测主任务跟踪误差和子任务在可用方向上的响应。处理现代硬约束、接触切换与摩擦界限应另查对应控制器实现。

## 评测

§4 以 SAI 仿真示例检验操作空间主任务与姿态／次级目标并发的行为。它是对任务优先级与控制效果的示例，不是跨机器人或分种子量化基准。

## 对比

运动学零空间投影回答哪些关节速度不改变主任务速度；本文用惯量和雅可比定义动力学一致投影，回答次级力矩如何不改变主任务加速度。不要把这个解耦条件当作接触或关节限位的安全约束。

## 结论

这篇论文的贡献是通过操作空间和动力学一致零空间组织主次任务；适用边界以动力学模型、可控方向和论文仿真条件为准。

## 局限

§4 是 SAI 仿真，包括多任务示例，不是量化真机安全验证，也不是后续浮基多接触算法或通用 HQP 求解器。未核实本文专属公开可运行代码；上图复述论文数据流，不是源码时序。

## 关联页面

- [全身控制](../concepts/whole-body-control.md)
- [零空间控制](../concepts/null-space-control.md)
- [机器人控制系统架构](../methods/robot-control-architecture.md)
- [人形机器人移动](../tasks/humanoid-locomotion.md)

## 参考来源

- [斯坦福作者实验室 PDF](https://khatib.stanford.edu/publications/pdfs/Khatib_2004_IJHR.pdf)
- [出版社 DOI](https://doi.org/10.1142/S0219843604000058)

## 推荐继续阅读

- [Khatib 1987 操作空间 formulation](./paper-operational-space-formulation.md)
- [ICRA 2006 人形全身控制框架](./paper-sentis-khatib-icra-2006-whole-body-control-framework.md)
