---
type: entity
tags: ["paper", "wbc", "hierarchical-control", "classic", "hmi-papers"]
status: complete
updated: 2026-12-12
venue: "International Journal of Humanoid Robotics 2(4), 505–518"
original:
  - ../../sources/papers/sentis-khatib-ijhr-2005-hierarchical-behavioral-primitives.md
summary: "Whole-Body Behaviors（HMI P002）：把全身行为拆成有严格优先级的行为基元：高优先级先占用自由度，低优先级只在动态一致零空间内工作。"
related:
  - ../concepts/whole-body-control.md
  - ./paper-operational-space-formulation.md
  - ./paper-hmi-stack-of-tasks.md
  - ../concepts/hqp.md
  - ../entities/humanoid-motion-intelligence.md
sources:
  - ../../sources/papers/sentis-khatib-ijhr-2005-hierarchical-behavioral-primitives.md
  - ../../sources/papers/hmi_p002_whole-body-behaviors-primitives.md
  - ../../sources/repos/humanoid-motion-intelligence.md
---

# Whole-Body Behaviors（HMI P002）

**Whole-Body Behaviors**（*Synthesis of Whole-Body Behaviors through Hierarchical Control of Behavioral Primitives*，2005）收录于具身智能研究室 [论文与项目总索引](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/README.md) **P002**，主分类为 **工程与实机部署**。本页是一手论文的独立详情，HMI 仅保留为策展入口。

## 一句话定义

把全身行为拆成有严格优先级的行为基元：高优先级先占用自由度，低优先级只在动态一致零空间内工作。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WBC | Whole-Body Control | 全身行为合成与多任务控制 |
| HQP | Hierarchical Quadratic Programming | 后来常见的层级二次规划求解形态 |
| CoM | Center of Mass | 平衡任务常用质心目标 |
| OSF | Operational Space Formulation | 任务空间动力学表述前驱 |

## 为什么重要

- 任务层在操作空间中描述手、质心或躯干等目标，利用任务空间动力学计算相应控制力；姿态层处理冗余关节，希望机器人在完成任务的同时维持自然或可控的全身构型。每增加一个低优先级任务，都要先投影到前面所有高优先级任务的动态一致零空间。于是“拿箱子”不是手、质心和躯干三个控制器简单叠加，而是一个有明确支配关系的递归结构。
- 在 HMI 六条技术路线中属于 **工程与实机部署**，补齐「总索引有条目、本库无下钻页」的缺口。
- 与相邻方法对照时，优先看问题设定与接口，而不是只记算法名。

## 核心信息

| 字段 | 内容 |
|------|------|
| HMI ID | P002 |
| 年份 | 2005 |
| 分组 | 工程与实机部署 |
| 开源状态 | 论文公开；未核实作者发布的同一实验源码 |
| 原文 | https://doi.org/10.1142/S0219843605000594 |

## 核心原理

1. §3 把激活的限位或其他约束放在操作任务之前。低层力矩通过高层约束零空间的转置映射，理想模型下不对受约束方向增加加速度。
2. §4 用前序任务投影后的雅可比 `J_{k|prec(k)} = J_k N_{prec(k)}` 计算该层任务惯量和操作空间力，再合成关节力矩。姿态仅使用余下自由度；递归判据是对任一前序 `i`，`J_i A⁻¹ N_{prec(k)}ᵀ = 0`，其中 `A` 为关节惯量。
3. 投影雅可比降秩不意味着低层任务必然还能完成。§4.3 将命令保留在可控方向，也可修改参考或撤下该任务。

```mermaid
flowchart LR
  S["关节状态与行为参考"] --> C["约束层：激活限位等基元"]
  C --> T["操作层：在前序零空间递归投影"]
  T --> R{"所需任务方向可控？"}
  R -->|"部分可控"| M["保留可控方向或修改参考"]
  R -->|"可控"| P["姿态层使用剩余自由度"]
  M --> U["合成关节力矩"]
  P --> U
```

## 工程实践

对照式 (14)–(22) 逐层检查投影雅可比秩和奇异值；记录高优先级误差，也记录被放弃的低层目标。§5 的关节限位在预设带内激活，PD 参考带速度饱和；按这个条件复核图 4/5，不要把结果理解为没有执行器极限的通用保障。

## 源码运行时序图

未核实作者发布的同一实验源码，以上仅据论文描绘方法流程，不是源码运行时序。

## 实验与评测

§5 为 **24 自由度仿真人形**，不是实机试验。关节限位在两种设置下都优先。同阶质心与手任务在触发限位后，质心水平稳态误差为 X 方向 1 cm、Y 方向 3 cm，手约差目标 22 cm（图 4）。改为质心先于手后，X/Y 质心最大误差各约 2 mm，手差目标 24 cm（图 5）。这是在同一仿真例中牺牲末端跟踪的对照，不是成功率。

## 局限与风险

理论上的无加速度耦合以所用模型、激活约束和可控方向为前提。任务切换连续性及执行器饱和需另外检查；本文没有真机控制频率、接触冲击或失效安全认证结果。

## 结论

严格排序的用途是明确多任务冲突时优先保哪个目标。这个仿真示例展示了如何用额外的手部误差换取更小的质心误差，并不证明任何动作都可行。

## 与其他工作对比

Whole-Body Behaviors 把 OSF 的单任务动力学推广到多优先级行为合成。与相邻页面对照，可看清它在层级实现与约束语义上的位置：

| 维度 | 本工作（Whole-Body Behaviors） | [OSF](./paper-operational-space-formulation.md) | [Stack of Tasks](./paper-hmi-stack-of-tasks.md) | [hqp](../concepts/hqp.md) |
|------|--------------------------------|-------------------------------------------------|-------------------------------------------------|---------------------------|
| 方法族 | 层级行为基元 + 动态一致零空间投影（力矩层） | 操作空间单任务运动/力动力学（前驱） | 软件化广义逆运动学栈（速度层） | 层级二次规划 |
| 层级如何实现 | 严格优先级，低优先级投影到高优先级动态一致零空间 | 单主任务 + 零空间次任务 | 前一任务雅可比零空间内速度层递归 | 各层间以不等式约束求解 |
| 求解层 | 关节力矩 | 关节力矩 | 广义速度 | 速度或力矩 |
| 冲突/约束语义 | 理想模型下低层不引入高层方向加速度；降秩时低层目标可能搁置 | 按方向选择运动/力子空间 | 以等式任务为主 | 原生表达限位/摩擦/接触等不等式 |
| 关系/取舍 | 把 OSF 从单任务推广到多优先级全身行为合成 | 提供其依赖的任务空间动力学基础 | 后来更工程化、落在速度层的实现 | 后来用 QP 统一硬约束的求解形态 |

## 关联页面

- [HMI 论文覆盖导读](../queries/hmi-papers-coverage.md)
- [Humanoid Motion Intelligence](./humanoid-motion-intelligence.md)
- [whole-body-control](../concepts/whole-body-control.md)
- [paper-operational-space-formulation](./paper-operational-space-formulation.md)
- [paper-hmi-stack-of-tasks](./paper-hmi-stack-of-tasks.md)
- [hqp](../concepts/hqp.md)
- [Robot Control System Architecture · 机器人控制系统架构](../methods/robot-control-architecture.md)：论文提出按严格优先级与动态一致零空间投影组织全身行为基元的分层控制架构。
- [Loco-Manipulation (移动操作)](../tasks/loco-manipulation.md)：论文以人形双手操作同时维持质心平衡与躯干姿态为例阐释全身移动操作中的任务优先级分配。

## 参考来源

- [作者公开全文与核对记录](../../sources/papers/sentis-khatib-ijhr-2005-hierarchical-behavioral-primitives.md)

- [sources/papers/hmi_p002_whole-body-behaviors-primitives.md](../../sources/papers/hmi_p002_whole-body-behaviors-primitives.md)
- [sources/repos/humanoid-motion-intelligence.md](../../sources/repos/humanoid-motion-intelligence.md)
- [HMI 论文总索引](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/README.md)

## 推荐继续阅读

- [DOI](https://doi.org/10.1142/S0219843605000594)
- [HMI 逐篇解读 P002](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P002.md)
