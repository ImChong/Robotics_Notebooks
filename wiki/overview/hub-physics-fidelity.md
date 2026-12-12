---
type: overview
tags: [hub, hub-physics-fidelity, simulation, physics, dynamics, contact, friction, sim2real, fidelity]
status: complete
updated: 2026-10-08
summary: "仿真物理保真度知识链汇总：从几何/URDF 精度 → 刚体动力学算法（ABA/RNEA）→ 接触/摩擦模型 → 执行器模型四层物理保真度的统一入口，串起各层对 sim2real gap 的贡献、建模成本与取舍，收纳分散的动力学/接触/摩擦/可微仿真概念页。"
sources:
  - ../../sources/sites/hub-physics-fidelity-primary.md
original: ../../sources/sites/hub-physics-fidelity-primary.md
---

# 仿真物理保真度（知识链汇总）

> **知识链汇总**：本页是相关概念/方法的统一入口；对应策展纵深见图谱 [路线视图](../../docs/graph.html?depth=sim2real) 与 [路线页](../../roadmap/depth-sim2real.md)。

## 一句话定义

**仿真物理保真度知识链** 关注「仿真把物理建到多准」这条**纵向链路**：从**几何/URDF 精度**，经**刚体动力学算法**与**接触/摩擦模型**，到**执行器模型**，逐层分析每层简化各自贡献哪一种 sim2real gap、代价与收益如何取舍。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 仿真到真机迁移工程主线 |
| URDF | Unified Robot Description Format | 机器人几何/惯量描述格式 |
| ABA | Articulated Body Algorithm | O(n) 正向动力学递归 |
| RNEA | Recursive Newton-Euler Algorithm | O(n) 逆动力学递归 |
| LCP | Linear Complementarity Problem | 硬接触互补问题，求导难 |
| DR | Domain Randomization | 域随机化，覆盖未建模残差 |
| SysID | System Identification | 系统辨识，反推物理参数 |

## 为什么重要

- **保真度不是单点而是链路**：几何标定误差会被上层动力学/接触逐级放大，单层最优 ≠ 全链最优。
- **每层补的 gap 不同**：几何补姿态漂移、动力学补长视界发散、接触/摩擦补打滑抖动、执行器补力矩跟踪——投错层等于白投。
- **保真度 × DR × SysID 互补**：先把能建准的建准，再用 DR 覆盖残差，而非用超大 DR 掩盖机理偏差。

## 本知识链覆盖什么

| 层次 | 典型问题 | 站内入口 |
|------|----------|----------|
| Query | 四层保真度端到端取舍决策树 | [仿真物理保真度链路选型指南](../queries/simulation-physics-fidelity.md) |
| 概念 | 保真度 ↔ sim2real gap 因果 | [Physics Fidelity ↔ Sim2Real Gap](../concepts/physics-fidelity-sim2real-gap.md) |
| ① 几何 | URDF 几何/惯量描述 | [URDF 描述](../concepts/urdf-robot-description.md) · [连杆惯量对照真机](../queries/urdf-link-inertia-real-robot-check.md) |
| ② 动力学 | ABA/RNEA 递归算法 | [Articulated Body Algorithms](../formalizations/articulated-body-algorithms.md) |
| ③ 接触/摩擦 | 接触与关节摩擦建模 | [Contact Dynamics](../concepts/contact-dynamics.md) · [Joint Friction Models](../concepts/joint-friction-models.md) |
| ④ 可微/补偿 | 可微仿真与摩擦补偿 | [Differentiable Simulation](../concepts/differentiable-simulation.md) · [Friction Compensation](../concepts/friction-compensation.md) |

## 工程分析与自动化工具

需要结构、热或流体分析时，转到 [CAE / CFD 代理工具与技能总览](./cae-cfd-agent-skills-landscape.md)，可从 [FEMIS Skill](../entities/test1card-femis-skill.md) 查看验证证据流程、从 [ParaView MCP](../entities/llnl-paraview-mcp.md) 查看后处理反馈。CAE/CFD 的网格、材料和边界验证与本页的模型保真度问题相接；这些工具不替代用于策略训练的刚体接触仿真器。

## 架构与路线图

```mermaid
flowchart LR
    L1["1. 几何与 URDF 精度 (几何 / 连杆惯量)"]
    L2["2. 刚体动力学算法 (ABA / RNEA / 浮动基与质心动力学)"]
    L3["3. 接触与摩擦模型 (Contact Dynamics / 关节摩擦模型)"]
    L4["4. 执行器与可微补偿 (可微仿真 / 摩擦补偿 / BAM / SAGE)"]
    SimReal["与 DR (域随机化) & SysID (系统辨识) 互补缩小 Sim2Real Gap"]

    L1 -->|"几何/惯量误差放大"| L2
    L2 -->|"长视界稳定性"| L3
    L3 -->|"打滑/抖动"| L4
    L4 -->|"力矩跟踪精度"| SimReal
```

## 与其他知识链的关系

- **[Sim2Real](./hub-sim2real.md)**：物理保真度是缩小 sim2real gap 的「建准」一侧，与域随机化/系统辨识互补。
- **[全身控制 (WBC)](./hub-wbc.md)**：浮动基/质心动力学是 WBC 的模型底座，保真度直接影响力分配精度。
- **[步态与移动 (Locomotion)](./hub-locomotion.md)**：接触/摩擦保真度决定腿式步态在真机上是否打滑、抖动。

## 一手资料核对：模型误差分层

BAM 对舵机摩擦的辨识不等于验证整个模拟器；MuJoCo 的 computation 文档说明广义动力学、约束与软接触的建模。做诊断时，先用离地轨迹隔离惯量和执行器，再用静态支撑/单次接触隔离碰撞几何和接触参数，最后在同一闭环策略下比较迁移误差。

## 核心原理

姿态和关节轨迹误差往往同时包含模型参数、接触条件和离散更新误差，应独立隔离各层而非只调一个摩擦系数。

## 工程实践

冻结同一机器人描述、参考信号与步长，分别保存无接触、低速接触和快切换的对照日志。

## 局限

单个部件或数据集的识别结果不能直接证明整机接触和 sim2real 可用性。

## 推荐继续阅读

从 [Sim2Real](../concepts/sim2real.md) 的参数与误差讨论切入。

## 关联页面

- [Physics Fidelity ↔ Sim2Real Gap](../concepts/physics-fidelity-sim2real-gap.md)
- [Contact Dynamics](../concepts/contact-dynamics.md)
- [Joint Friction Models](../concepts/joint-friction-models.md)
- [Friction Compensation](../concepts/friction-compensation.md)
- [Differentiable Simulation](../concepts/differentiable-simulation.md)
- [URDF 描述](../concepts/urdf-robot-description.md)
- [URDF 连杆惯量对照真机检查](../queries/urdf-link-inertia-real-robot-check.md)
- [Articulated Body Algorithms](../formalizations/articulated-body-algorithms.md)
- [Floating Base Dynamics](../concepts/floating-base-dynamics.md)
- [Centroidal Dynamics](../concepts/centroidal-dynamics.md)
- [Procedural Terrain Generation](../concepts/procedural-terrain-generation.md)

## 参考来源
- [本轮一手资料核对](../../sources/sites/hub-physics-fidelity-primary.md)

- 本库归纳自 [仿真物理保真度链路选型指南](../queries/simulation-physics-fidelity.md)、[Physics Fidelity ↔ Sim2Real Gap](../concepts/physics-fidelity-sim2real-gap.md)
- 知识链定义：[docs/depth-filters.js](../../docs/depth-filters.js)（`physics-fidelity` 命中规则）
- 上游原始资料（本链概念页共同的 ingest 来源）：[四足机器人：从动力学建模到强化学习](../../sources/courses/quadruped_control_simulation_rl_curriculum.md)、[BAM：舵机扩展摩擦模型辨识（arXiv:2410.08650）](../../sources/papers/bam_extended_friction_servos_arxiv_2410_08650.md)、[SAGE：Sim2Real 执行器差距估计](../../sources/repos/sage-sim2real-actuator-gap.md)
