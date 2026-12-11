---
type: entity
tags: ["paper", "wbc", "momentum-control", "inverse-dynamics", "humanoid", "hmi-papers"]
status: complete
updated: 2026-12-12
venue: "Autonomous Robots 40(3):473–491 (2016)"
project_id: paper-momentum-control-hierarchical-id
arxiv: "1410.7284"
doi: "10.1007/s10514-015-9476-6"
original:
  - ../../sources/papers/herzog_2016_momentum_control_hierarchical_inverse_dynamics_arxiv_1410_7284.md
summary: "Momentum Control（HMI P004）：以质心线/角动量为高层平衡目标，用层级逆动力学在浮基动力学与接触约束内求加速度、接触力与力矩。"
related:
  - ../concepts/centroidal-dynamics.md
  - ../concepts/whole-body-control.md
  - ../concepts/tsid.md
  - ./paper-hmi-stack-of-tasks.md
  - ../entities/humanoid-motion-intelligence.md
sources:
  - ../../sources/papers/herzog_2016_momentum_control_hierarchical_inverse_dynamics_arxiv_1410_7284.md
  - ../../sources/papers/hmi_p004_momentum-control-hierarchical-id.md
  - ../../sources/repos/humanoid-motion-intelligence.md
---

# Momentum Control with Hierarchical Inverse Dynamics on a Torque-Controlled Humanoid（力矩控制人形机器人上的层级逆动力学动量控制，HMI P004）

**Momentum Control**（*Momentum Control with Hierarchical Inverse Dynamics on a Torque-Controlled Humanoid*，2016）收录于具身智能研究室 [论文与项目总索引](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/README.md) **P004**，主分类为 **工程与实机部署**。本页为独立论文详情；论文的证据以 arXiv v2 和正式期刊书目为准，HMI 只保留为策展入口。

## 一句话定义

以质心线/角动量为高层平衡目标，用层级逆动力学在浮基动力学与接触约束内求加速度、接触力与力矩。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| ID | Inverse Dynamics | 由期望加速度/接触求力矩 |
| CoM | Center of Mass | 线动量相关质心量 |
| WBC | Whole-Body Control | 全身多任务控制 |
| QP | Quadratic Program | 接触与任务约束下的优化求解 |

## 为什么重要

在多个任务与硬件约束同时存在时，单独生成关节运动并不能说明目标接触力可实现。本文将物理一致性和力矩限制置于最高层，再在剩余可行空间分配平衡和运动任务，提供了一条力矩控制真机闭环的实验证据。

## 核心原理

- **先消去力矩，再求任务。** 将浮基刚体动力学拆成驱动行和六条浮基 Newton–Euler 方程。QP 优化广义加速度与接触力旋量，不再显式优化关节力矩；求解后代回驱动行恢复力矩。力矩上下界仍约束决策变量，不会因消元而消失。
- **约束按优先级保护。** §2 的零空间参数化保持上层等式结果，上层不等式的松弛结果受到保留；最高层采用浮基 Newton–Euler 方程与力矩限制。接触运动、CoP、摩擦与加速度限位的具体层级随任务设置变动，应按表 1、2、4 区分。
- **动量是接触力目标而不是固定接触力分配。** §3 先将接触力旋量映射为质心处的线、角动量变化率，再用 LQR 按接触姿态计算反馈增益。将期望力投影回动量空间后，接触内力仍可在任务允许的方向优化。实验对关键接触姿态求无限时域增益，过渡时插值，并非在线 MPC。

```mermaid
flowchart LR
  OBS["IMU 与腿运动学"] --> EST["估计浮基状态"]
  EST --> DYN["构造动力学与接触模型"]
  EST --> MOM["按接触构型计算 LQR 动量目标"]
  REF["运动与接触参考"] --> MOM
  REF --> QP["层级 QP：加速度与接触力旋量"]
  DYN --> QP
  MOM --> QP
  QP --> TAU["驱动行恢复关节力矩"]
  TAU --> FORCE["执行器局部力／力矩反馈"]
  FORCE --> OBS
```

## 工程实践

图 4 的实际控制链分三层：状态估计融合 IMU 与腿运动学，任务层运行层级 QP，液压执行器以负载传感器闭合低层力矩跟踪。作者不使用额外的关节空间位置 PD 稳定环；这不意味着没有底层反馈，也不意味着任务栈里不能用 PD 形式的运动任务。

迁移时应分别记录通信和控制周期、各接触配置下的求解时间尖峰、计划触地与测得接触的差异，以及实测关节力矩跟踪。只测平均 QP 耗时不能验收硬实时截止。图示依据原文图 4 与式 (12)–(14)、(21)–(25)，不是已核验的公开代码时序。

## 源码运行时序图

**不适用。** 固定版本原文及 MPI-IS 书目未链接复现实验的官方源码；原文给出求解器实现说明与作者演示，不等于可运行代码。本次未执行仿真或真机。

## 实验与评测

| 设置 | 论文证据 | 不能据此推出 |
|------|----------|--------------|
| 14 DoF Sarcos 真机（躯干自由度锁定） | §4–5：双腿各 7 个自由度，文中报告 1 kHz 控制环。表 2 双支撑最大求解 0.90 ms；表 4 单支撑任务记录到 1.05 ms。 | 不是 25 DoF 真机控制，也未证明所有求解都小于 1 ms。 |
| 25 DoF 整体模型的仿真迈步计时对照 | §5.1、表 1、图 5：在 i7-2600 上双支撑最坏求解时间约由 5 ms 降至 3 ms；原文报告约 40% 降幅。 | 这是受指定接触、层级和硬件影响的求解计时，不是实机控制频率，也不是整机端到端时延。 |
| 真机平衡、跟踪与接触切换 | §5、图 6–11：双脚推扰、移动／倾斜支撑、从双支撑转到单支撑与摆动脚跟踪；单脚摆动实验的图 11 示例峰值约 270 N。 | 样例依赖推扰位置、方向、脉冲与支撑状态；不能作为通用抗扰额定值或连续行走验证。 |

## 局限与风险

- 依赖浮基状态估计、接触假设及可靠的低层力矩跟踪。CAD 模型未覆盖软管、电子元件和摩擦；作者报告真机更快、更大幅度的摆动脚笛卡尔跟踪不够理想。
- 表 2、4 中动量和姿态项可位于同一层，层内仍有加权取舍；不是「动量严格压过所有局部任务」。提前规划接触过渡并插值增益，不能从插值推出一般稳定性。
- 论文将高层规划与持续行走留作后续工作。

## 结论

本文的贡献是把接触力表达下的质心动量反馈放入可在指定真机闭环运行的层级逆动力学。读性能时应同时注明自由度、接触状态、求解时间口径和真机／仿真的区别。

## 与其他工作对比

Momentum Control 与本库同族的层级控制页面差异，主要在于「求解落在哪一层」以及「是否显式处理接触力」：

| 维度 | 本工作（Momentum Control） | [Stack of Tasks](./paper-hmi-stack-of-tasks.md) | [tsid](../concepts/tsid.md) |
|------|----------------------------|-------------------------------------------------|-----------------------------|
| 方法族 | 层级逆动力学（加速度 + 接触力 + 力矩一致求解） | 层级广义逆运动学（速度层任务栈） | 任务空间逆动力学求解框架 |
| 求解输出 | 广义加速度、接触力、关节力矩 | 广义速度或其积分后的姿态命令 | 加速度/力矩（含接触约束） |
| 接触与摩擦 | 显式纳入摩擦锥、单边接触与力矩/关节限制 | 不含接触力，仅几何/速度任务 | 含接触力与动力学约束 |
| 高层目标 | 以质心线、角动量变化为平衡任务，位置按实验任务而定（见 [centroidal-dynamics](../concepts/centroidal-dynamics.md)） | 末端/质心的几何误差 | 任务加速度跟踪 |
| 关系/取舍 | 比纯 IK 多出动力学与接触可行域，可直接产出力矩；代价是求解更重、依赖正确的接触计划 | 需下游动力学层补力控 | 是相关求解框架，不代表本文使用该软件 |

## 关联页面

- [Inverse Dynamics Control（逆动力学控制，IDC）](../methods/inverse-dynamics-control.md) — 质心动量目标需在浮基动力学与接触约束内转成加速度、接触力和力矩。
- [Balance Recovery（平衡恢复）](../tasks/balance-recovery.md) — 动量目标的价值应在平衡与受扰恢复任务中检验，局部关节姿态不能代替整体可行性。

- [HMI 论文覆盖导读](../queries/hmi-papers-coverage.md)
- [Humanoid Motion Intelligence](./humanoid-motion-intelligence.md)
- [centroidal-dynamics](../concepts/centroidal-dynamics.md)
- [whole-body-control](../concepts/whole-body-control.md)
- [tsid](../concepts/tsid.md)
- [paper-hmi-stack-of-tasks](./paper-hmi-stack-of-tasks.md)

## 参考来源

- [arXiv v2 全文归档](../../sources/papers/herzog_2016_momentum_control_hierarchical_inverse_dynamics_arxiv_1410_7284.md) · [原文 PDF](https://arxiv.org/pdf/1410.7284v2) · [期刊 DOI](https://doi.org/10.1007/s10514-015-9476-6)
- [sources/papers/hmi_p004_momentum-control-hierarchical-id.md](../../sources/papers/hmi_p004_momentum-control-hierarchical-id.md)
- [sources/repos/humanoid-motion-intelligence.md](../../sources/repos/humanoid-motion-intelligence.md)
- [HMI 论文总索引](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/README.md)

## 推荐继续阅读

- 先读 §2.3 的力矩消元和 §3.2 的动量空间投影，再对照图 4、表 1/2/4 核对实际执行链与两种计时设定。
- [HMI 逐篇解读 P004](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P004.md)
