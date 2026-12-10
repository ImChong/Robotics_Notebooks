---
type: concept
tags: [locomotion, gait, CPG, rhythm, legged-robots, mpc]
status: complete
updated: 2026-12-10
summary: "Gait Generation 研究步态时序和足端节律如何组织，是 locomotion 高层模式设计的重要模块。"
sources:
  - ../../sources/papers/mpc.md
original:
  - ../../sources/papers/mpc.md
---

# Gait Generation（步态生成）

**Gait Generation** 是腿式机器人运动控制中负责**决定步态模式（gait pattern）的模块**：确定各腿的支撑/摆动相时序、步频、步幅范围，为步位规划和质心轨迹优化提供时序框架。步态生成是运动速度、能耗和稳定性之间的权衡起点。

## 一句话定义

> 步态生成决定的是"腿的节律"——哪条腿先动、动多久、多快——是比步位规划更高层的时序编排，也是机器人从慢走到疾跑的关键调节器。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| ANYmal | ANYbotics Quadruped | ANYbotics 的四足机器人研究平台 |
| legged_gym | Legged Gym | 足式机器人 RL 训练的常用开源框架 |
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |
| MPC | Model Predictive Control | 滚动时域内优化控制序列的预测控制 |
| Locomotion | Robot Locomotion | 足式/人形等无轮移动能力的总称 |
| DCM | Divergent Component of Motion | 质心发散分量，用于落脚点与平衡调节 |
| MuJoCo | Multi-Joint dynamics with Contact | 接触丰富的刚体物理仿真引擎 |
| Reward | Reward Function | 塑造强化学习策略行为的标量反馈 |

---

## 为什么重要

步态生成处于高层速度指令与底层落脚点/WBC 之间，决定机器人在静止、慢走与高速奔跑间的支撑相时序转换，直接约束稳定性、峰值功率与机械冲击。

## 常见步态类型

| 步态 | 支撑腿数 | 速度范围 | 典型机器人 |
|------|---------|---------|-----------|
| **Static walk** | 3-4 | 慢速 | 工业臂式机器人、重型机械 |
| **Trot** | 2（对角） | 中速 | ANYmal, Spot, Unitree A1/Go1 |
| **Pace** | 2（同侧） | 中速 | 骆驼步态，稳定但侧倾大 |
| **Canter / Gallop** | 1-2（动态） | 高速 | MIT Cheetah, Stanford Doggo |
| **Bound** | 2（前后） | 高速 | 四足高速奔跑 |
| **Pronk** | 4 同时腾空 | 跳跃 | 极限速度 / 跨越障碍 |

**双足步态**额外包含：Walking（始终有支撑脚）、Running（有腾空相）、Jumping（单次腾空）。

---

## 核心原理与主流方法

### 1. 中枢模式生成器（CPG, Central Pattern Generator）

- **生物来源**：脊椎动物脊髓中负责协调肢体节律运动的神经网络
- **数学实现**：耦合振荡器（Hopf oscillator、Matsuoka oscillator）
- **输出**：各腿的相位信号 → 调制摆动/支撑时序
- **优点**：天然节律性，平滑，对扰动有一定鲁棒性
- **局限**：参数调整复杂，与地形感知集成困难

```
腿 i 振荡器：  ẋᵢ = f(xᵢ, xⱼ, φᵢⱼ)
相位耦合约束：  φᵢⱼ = π (trot), 0 (pace), π/2 (walk)...
```

### 2. 参数化步态（时钟式控制）

- **核心思路**：手工设计步态调度器：给定速度命令 → 查表/插值得到步频、duty factor
- **代表实现**：legged_gym 里的 gait scheduler，Walk These Ways 的步态参数条件化
- **优点**：直接可调，易与 RL 策略结合（步态参数作为 condition vector）
- **局限**：步态切换边界需手工设计，不能自动发现最优步态

### 3. MPC 联合优化（接触序列优化）

- **核心思路**：把接触时序（哪只脚在哪段时间内接触地面）作为 MPC 的优化变量或调度参数
- **代表工作**：Bledt & Kim (MIT), Farbod Farshidian (ETH RSL)  
- **优点**：可根据地形和速度自适应调整步态
- **局限**：混合整数优化，计算量大，通常需要热启动和步态序列枚举

### 4. 数据驱动 / RL 步态发现

- **核心思路**：RL 策略在训练中自动涌现步态行为（不显式编码步态）
- **代表工作**：Rudin 2022（legged_gym），学出来的策略在中速时自然形成 trot
- **显式多步态 + 生物力学切换**：[Learning to Adapt（Nature MI 2025）](../entities/paper-learning-to-adapt-bio-inspired-quadruped-gait.md) 用 **πG + BGS + πL** 部署 **8 种 gait** 并由 **CoT/τ%/Wext/接触误差** 在线选 gait（与 [Walk These Ways](../entities/paper-walk-these-ways-quadruped-mob.md) 的 **MoB 行为参数 b** 是不同接口）
- **优点**：策略驱动，不需要手工设计步态切换
- **局限**：涌现步态可能在某些速度区间不稳定，难以保证特定步态约束；显式多 gait 栈仍依赖 **BGS/指标设计**

---

## 工程实践（控制栈定位与 RL 诱导）

```
速度命令（高层导航）
      ↓
  步态生成（本页）  ←── 地形高度 / 速度自适应
      ↓
  步位规划（contact sequence）
      ↓
质心轨迹规划（DCM / MPC）
      ↓
  全身运动控制（WBC）
```

---

## 与 RL 步态的关系

RL 策略通常不显式区分步态生成和策略执行——步态由奖励函数间接诱导：
- **接触奖励**：对期望接触模式给正奖励（legged_gym 里的 `feet_air_time` 奖励）
- **节律惩罚**：对非规律步态给负奖励
- **命令条件化**（Walk These Ways）：速度命令 → 策略自动选择对应步态

---

## 外骨骼中的人体步态相位估计

腿式机器人的步态生成安排机器人自身的支撑/摆动时序；外骨骼中的人体步态相位估计则为助力时机提供周期状态信号，两者相关但不是同一个控制模块。针对地形变化的模式条件化振荡器案例见 [DA-AO：外骨骼辅助中的步态相位估计](../entities/paper-data-augmented-adaptive-oscillators.md)。

---

## 局限与风险

- 显式时钟调度的步态切换边界需手工标定，强扰动下可能与真实接触状态脱节；纯 RL 涌现步态则可能在未训练速度区间出现非对称或高频颤振。

## 机制与关系图

```mermaid
flowchart TD
    CMD["速度命令 (高层导航)"] --> GG
    TER["地形高度与状态反馈"] --> GG
    subgraph GG["Gait Generation (步态生成四类路线)"]
        CPG["CPG 耦合振荡器 (相位耦合约束)"]
        CLK["参数化时钟调度 (步频 / duty factor)"]
        MPCG["MPC 接触序列优化"]
        RLG["RL 涌现步态 / BGS 多步态切换"]
    end
    GG -->|"输出支撑与摆动相时序"| FS["步位规划 (Contact Sequence)"]
    FS --> COM["质心轨迹规划 (DCM / MPC)"]
    COM --> WBC["全身运动控制 (WBC)"]
```

## 参考来源

- [sources/papers/mpc.md](../../sources/papers/mpc.md) — ingest 档案（MPC 接触序列优化）
- Ijspeert, *Central Pattern Generators for Locomotion Control in Animals and Robots: A Review* (2008) — CPG 综述
- Bledt et al., *MIT Cheetah 3: Design and Control of a Robust, Dynamic Quadruped Robot* (2018)

---

## 关联页面

- [Locomotion](../tasks/locomotion.md) — 步态生成是 locomotion pipeline 的核心调度层
- [Footstep Planning](./footstep-planning.md) — 步位规划是步态生成的下游
- [Model Predictive Control](../methods/model-predictive-control.md) — MPC 实现自适应步态优化
- [Capture Point / DCM](./capture-point-dcm.md) — 步态时序影响 DCM 稳定域
- [Legged Gym](../entities/legged-gym.md) — legged_gym 中的 gait scheduler 参数化实现
- [Learning to Adapt（Nature MI 2025）](../entities/paper-learning-to-adapt-bio-inspired-quadruped-gait.md) — BGS 步态参考 + πG 生物力学切换
- [easy_quadruped](../entities/easy-quadruped.md) — Pupper Trot 相位调度 + MuJoCo 任务序列调参实例

---

## 推荐继续阅读

- Ijspeert et al., *Dynamical movement primitives: learning attractor models for motor behaviors*
- Margolis et al., *Walk These Ways: Tuning Robot Walking with a Reward Curriculum*

## 一句话记忆

> 步态生成是腿式机器人的"节拍器"——它决定各腿的起落时序，让机器人在不同速度和地形下选择合适的运动节律，从慢步到奔跑都有对应的协调模式。
</content>
