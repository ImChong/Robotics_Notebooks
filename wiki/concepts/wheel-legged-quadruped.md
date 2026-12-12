---
type: concept
tags: [wheel-legged, quadruped, locomotion, hybrid, unitree]
status: complete
updated: 2026-12-12
summary: "轮足四足机器人在四条腿末端集成驱动轮，平地偏滚动效率，崎岖地形仍依赖足式步态；典型如 Unitree Go2W / B2W，仿真可走 robot_lab 或厂商官方 Lab（Deep Robotics rl_training、DDT_Lab）。"
original: ../../sources/papers/aware_arxiv_2604_23761.md
sources:
  - ../../sources/repos/robot_lab.md
  - ../../sources/repos/rl_training.md
  - ../../sources/repos/ddt_lab.md
  - ../../sources/repos/tita_rl.md
  - ../../sources/papers/mujica_arxiv_2605_13058.md
  - ../../sources/papers/aware_arxiv_2604_23761.md
related:
  - ../tasks/hybrid-locomotion.md
  - ../tasks/locomotion.md
  - ../entities/unitree.md
  - ../entities/robot-lab.md
  - ../entities/deeprobotics-rl-training.md
  - ../entities/ddt-lab.md
  - ../entities/tita-rl.md
  - ./wheel-legged-biped.md
  - ../entities/legged-gym.md
  - ../entities/paper-mujica-wheel-legged-multi-skill.md
  - ../entities/paper-aware-wheeled-legged-reflexive-evasion.md
  - ../entities/paper-locowm.md
---

# 轮足四足机器人（四轮足 / Wheel-Legged Quadruped）

## 一句话定义

轮足四足机器人在四条腿末端集成驱动轮，平地偏滚动效率与能效，崎岖地形仍依赖足式步态；典型量产如 Unitree Go2W / B2W，仿真资产可按 [robot_lab](../entities/robot-lab.md) 机型表接入。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| URDF | Unified Robot Description Format | 统一机器人描述格式 |
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |
| IMU | Inertial Measurement Unit | 惯性测量单元，提供加速度与角速度 |
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |
| Locomotion | Robot Locomotion | 足式/人形等无轮移动能力的总称 |
| legged_gym | Legged Gym | 足式机器人 RL 训练的常用开源框架 |

## 为什么重要

- **能效与续航**：相比同等尺度下持续高频踏步的纯足式，轮式成分可降低平坦工况能耗。
- **室内外过渡**：仓储、园区道路等结构化路面追求吞吐量；切入非结构化地带仍希望保留腿式越障能力。
- **研究与仿真资产**：与纯四足共用大量 URDF / RL locomotion 管线（速度指令跟踪、域随机化），在开源框架里常与「四足」「人形」并列作为独立机型注册。

## 核心机制

轮足四足机器人在四条腿末端集成驱动轮，平地偏滚动效率，崎岖地形仍依赖足式步态；典型如 Unitree Go2W / B2W，仿真可走 robot_lab 或厂商官方 Lab（Deep Robotics rl_training、DDT_Lab）。

```mermaid
flowchart LR
    A["输入观测/条件信号"] --> B["核心建模与策略/估计模块"]
    B --> C["输出控制动作/状态估计"]
```

## 工程实践

- 在工程复现与系统集成中需明确实时预算、硬件接口/仿真环境版本与安全保护阈值，并按目标平台标定关键超参。

## 形态要点

1. **混合运动学**：同一套腿上既要满足 **轮速–地面滚动约束**，又要满足 **抬腿–摆动–落地** 的步态周期；控制器需在滚动、踏步或二者混合之间调度。
2. **接触与滑移**：轮胎–地面摩擦、侧滑与制动不同于足端橡胶垫；状态估计需处理轮速计与 IMU 融合的可观测性问题。
3. **仿真建模**：除关节与连杆外，往往需明确 **轮半径、摩擦锥、滚动阻力**，否则 Sim2Real 在「滑行」模态上容易失真。

```mermaid
flowchart TD
    Terrain["外部地形与任务工况"] --> Flat["结构化平地与道路"]
    Terrain --> Rough["非结构化地形与高台障碍"]
    Flat -->|"轮式滚动优先 (高能效与续航)"| Control["混合运动控制调度 (轮速滚动约束 + 足式步态周期)"]
    Rough -->|"足式步态与混合越障"| Control
    State["状态估计 (IMU + 关节编码器 + 轮速计融合处理滑移)"] --> Control
    Sim["仿真资产与建模 (URDF + 轮半径 / 摩擦锥 / 滚动阻力 + 域随机化)"] -->|"Sim2Real 迁移"| Control
```

## 代表型号（与本库仿真入口）

下列型号出现在 IsaacLab 生态扩展框架 **robot_lab** 的机型枚举中（用于任务与资产划分），**不等同于性能排名或采购建议**：

| 类别（robot_lab） | 典型型号 |
|-------------------|-----------|
| 轮足（Wheeled） | Unitree **Go2W** / **B2W**、Deeprobotics **M20**、DDTRobot **Tita**、Zsibot **ZSL1W**、Magiclab **MagicDog-W** |

仿真与任务扩展入口：[robot_lab](../entities/robot-lab.md)。厂商官方 Isaac Lab 训练仓：[Deep Robotics rl_training](../entities/deeprobotics-rl-training.md)（M20 rough）、[DDT_Lab](../entities/ddt-lab.md)（D1 / Tita + NP3O）。

## 控制与学习案例

- **多技能盲走 + 极限高台：** [MUJICA](../entities/paper-mujica-wheel-legged-multi-skill.md)（arXiv:2605.13058，ICRA 2026）在 **Go2-W** 上用 **单一本体策略** 联合全向移动、高台攀爬与摔倒恢复，并以 **DC 电机硬约束（P3O）** 与 **高层技能选择器** 实现零样本 sim2real；真机报告 **1 m 室内高台** 与连续多技能任务链。
- **高动态反射式避障：** [AWARE](../entities/paper-aware-wheeled-legged-reflexive-evasion.md)（arXiv:2604.23761）在 **Deep Robotics M20** 上用 **高层 RAR 威胁决策 + 低层双专家硬切换**（导航全向 / 高动态敏捷）做快速障碍反射规避，涌现前冲与侧闪；Isaac Lab + 真机抛箱/棍戳/脚踢验证。
- **背载非固定载荷高精度行走：** [LocoWM](../entities/paper-locowm.md)（arXiv:2609.39179，CASIA 等）在 **Go2-W** 上用 **世界模型预测 task substate + preactive 残差** 做地形调平、加减速倾角补偿与推扰恢复；真机零样本，**已开源**。
- **厂商官方训练入口：** M20 速度跟踪可走 [rl_training](../entities/deeprobotics-rl-training.md) 的 `Rough-Deeprobotics-M20-v0`；D1 / Tita 走 [DDT_Lab](../entities/ddt-lab.md) 的 NP3O 任务族。

## 与相邻概念的关系

- **纯四足**：无驱动轮的足式平台，更偏崎岖地形与腿式 RL 基准；量产与研究机型分布见各硬件实体页。
- **[Hybrid Locomotion](../tasks/hybrid-locomotion.md)**：更广义的「多模态运动」（含人形变形、轮–腿切换等）；本页只覆盖 **四足底盘 + 足端轮** 这一子类。
- **人形轮足（如 X2-N）**：同为轮足混合，但是 **双足 + 上肢** 的可变形构型，任务侧重 loco-manipulation，参见 Hybrid Locomotion 中的代表系统描述。
- **[轮腿双足 / 双轮足](./wheel-legged-biped.md)**：只有 **两条腿 + 两只驱动轮**（TITA / Flamingo / CJ-003），是倒立摆式平衡，不是本页的四轮足。TITA 的 Isaac Gym 官方训练仓是 [tita_rl](../entities/tita-rl.md)，Isaac Lab 官方仓仍走 [DDT_Lab](../entities/ddt-lab.md)。

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- [Hybrid Locomotion](../tasks/hybrid-locomotion.md)
- [Locomotion](../tasks/locomotion.md)
- [Unitree](../entities/unitree.md)
- [robot_lab](../entities/robot-lab.md)
- [Deep Robotics rl_training](../entities/deeprobotics-rl-training.md)
- [DDT_Lab](../entities/ddt-lab.md)
- [legged_gym](../entities/legged-gym.md)
- [MUJICA（轮足多技能统一控制）](../entities/paper-mujica-wheel-legged-multi-skill.md)
- [AWARE（轮足高动态反射式避障）](../entities/paper-aware-wheeled-legged-reflexive-evasion.md)
- [轮腿双足（双轮足）](./wheel-legged-biped.md)
- [tita_rl](../entities/tita-rl.md)

## 参考来源

- [robot_lab](../../sources/repos/robot_lab.md)
- [Deep Robotics rl_training](../../sources/repos/rl_training.md)
- [DDT_Lab](../../sources/repos/ddt_lab.md)
- [MUJICA（arXiv:2605.13058）](../../sources/papers/mujica_arxiv_2605_13058.md)
- [AWARE（arXiv:2604.23761）](../../sources/papers/aware_arxiv_2604_23761.md)
- [tita_rl](../../sources/repos/tita_rl.md)

## 继续阅读

- [hybrid-locomotion](../tasks/hybrid-locomotion.md)
- [locomotion](../tasks/locomotion.md)
- [unitree](../entities/unitree.md)
