---
type: task
tags: [locomotion, hybrid, wheel-legged, transformable, whole-body]
status: complete
summary: "Hybrid Locomotion 关注结合不同运动模式（如轮腿结合、双足/四足切换）的机器人系统及其控制挑战。"
updated: 2026-12-10
sources:
  - ../../sources/papers/x2n_transformable.md
  - ../../sources/papers/mujica_arxiv_2605_13058.md
  - ../../sources/papers/aware_arxiv_2604_23761.md
  - ../../sources/papers/bioinspired_multimodal_robotics_scirobotics_2026.md
  - ../../sources/repos/tita_rl.md
  - ../../sources/repos/wheel_legged_genesis.md
  - ../../sources/repos/isaac_rl_two_wheel_legged_bot.md
original: ../../sources/papers/aware_arxiv_2604_23761.md
related:
  - ../concepts/wheel-legged-quadruped.md
  - ../concepts/wheel-legged-biped.md
  - ../entities/tita-rl.md
  - ../entities/wheel-legged-genesis.md
  - ../entities/isaac-rl-two-wheel-legged-bot.md
  - ../entities/paper-mujica-wheel-legged-multi-skill.md
  - ../entities/paper-aware-wheeled-legged-reflexive-evasion.md
  - ../entities/paper-bioinspired-multimodal-robotics.md
  - ../entities/paper-mimicagent.md
---

# Hybrid Locomotion (混合运动)

## 一句话定义

**混合运动（Hybrid Locomotion）**：机器人系统能通过不同的机械模式进行运动，最常见的是轮腿混合（Wheel-legged）以及形态可变（Transformable）的设计。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Locomotion | Robot Locomotion | 足式/人形等无轮移动能力的总称 |
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |
| Manipulation | Robot Manipulation | 抓取、移动、操作物体的任务总称 |

## 为什么重要

将轮式高速高能效巡航与腿足高越障/上下楼能力结合在统一本体与策略下，是突破单一足式或纯轮式平台地形与续航瓶颈的核心路径。

## 核心原理（技术路线与挑战）

### 核心挑战

1. **模态切换（Mode Transition / Transformation）：** 如何在不同结构形态或运动模式（例如，双足行走模式切换到带轮滑行模式）之间实现平稳和高效的转换。
2. **全身协调（Whole-body Coordination）：** 在特定的形态下（特别是包含上肢和双腿的完整平台），如何实现下肢移动与上肢操作的协调。
3. **混合控制框架（Hybrid Control Framework）：** 传统控制中需要分别针对不同模态设计控制器并处理切换逻辑，现代趋势逐渐使用强化学习（RL）来提供统一的策略。

> **评测语言扩展：** 跨介质仿生多模态（走/飞/游/爬等）的上位综述见 [Bioinspired multimodal robotics（Science Robotics 2026）](../entities/paper-bioinspired-multimodal-robotics.md)，用 **边际成本 / 组件复用率 / 切换代价 / 性能增益** 等指标评估「结构共享是否换来任务级收益」——与本页轮腿混合切片互补。

## 技术路线

```mermaid
flowchart TD
  S["本体状态 / 外部威胁特征"] --> R{"模态与技能决策<br/>(技能指示或高层选择器)"}
  R -->|"平坦地形"| W["轮式高速全向滑行"]
  R -->|"台阶 / 高台 / 障碍"| L["腿足迈步 / 攀爬与恢复"]
  R -->|"动态威胁规避"| A["高动态反射敏捷专家"]
  W --> U["统一全身策略 / 电机包络约束"]
  L --> U
  A --> U
```

- **基于强化学习的统一控制（RL-based Unified Control）：** 采用 RL 学习统一的全身控制（Whole-body control）策略，通过端到端的方式处理变形态、轮式移动、步行以及操作等多任务并发的需求。

## 工程实践与代表系统

### 代表系统

### MUJICA（Unitree Go2-W 轮足四足）

- [MUJICA](../entities/paper-mujica-wheel-legged-multi-skill.md)（arXiv:2605.13058）在 **轮足四足** 上实现 **全向滚动、高台攀爬、摔倒恢复** 三类异构技能的 **单策略联合学习**，并用 **技能指示变量 + 高层选择器** 做自主模态切换（纯本体，无外部感知）。
- 强调 **轮–腿协同** 与 **DC 电机速度–扭矩包络** 约束，真机零样本完成 **1 m 高台** 与楼梯/坡道/高台连续任务链。

### MimicAgent（Go2 / Go2-W 文本→轨迹→RL）

- [MimicAgent](../entities/paper-mimicagent.md)（CMU，arXiv:2609.24145）用 LLM 生成 **粗参考轨迹** 再 example-guided RL，覆盖 **Go2-W** 侧 flip、双足 skating 等 wheeled-quadruped 技能；与 MUJICA 的「单策略多技能指示」互补，强调 **缺 mocap 时用 agent 合成参考**。截至 2026-10-30 四足代码仓仅有占位 README（人形仓已公开运动学生成代码）。

### AWARE（Deep Robotics M20 高动态反射避障）

- [AWARE](../entities/paper-aware-wheeled-legged-reflexive-evasion.md)（arXiv:2604.23761）面向 **快速动态障碍** 的反射式规避：高层用 RAR 威胁特征输出速度指令并 **硬切换** 低层双专家（导航全向 / 高动态敏捷）。
- 相对 MUJICA 的盲走多技能，AWARE 强调 **外源威胁下的滚动/踏步逃逸** 与导航↔反射连续切换；真机场景含抛箱、棍戳、脚踢。

### 轮腿双足（TITA / Flamingo / CJ-003）

- 形态切片见 [轮腿双足](../concepts/wheel-legged-biped.md)：两条腿 + 两只驱动轮，平地倒立摆平衡，越障靠调腿长。
- 开源训练入口：[tita_rl](../entities/tita-rl.md)（Isaac Gym + NP3O，官方 TITA）、[DDT_Lab](../entities/ddt-lab.md)（Isaac Lab 官方继任）、[lab.flamingo](../entities/isaac-rl-two-wheel-legged-bot.md)（Isaac Lab 2.0 + CaT）、[wheel_legged_genesis](../entities/wheel-legged-genesis.md)（Genesis → MuJoCo）。

### X2-N (Transformable Wheel-legged Humanoid)
- 结合了类人（humanoid）形态和轮腿（wheel-legged）形态的高自由度可变形机器人。
- 采用基于 RL 的控制框架统一处理 locomotion（运动）、transformation（变形）和 manipulation（操作）。
- 展示了出色的动态滑行、爬楼梯和包裹配送等 Loco-manipulation 能力。

## 局限与风险

- 跨模态切换容易出现模式混淆与电机转速-扭矩包络越界；轮腿/变构形机械死重与密封可靠性常限制实际部署收益。

## 关联页面

- [轮足四足机器人（四轮足）](../concepts/wheel-legged-quadruped.md)
- [轮腿双足（双轮足）](../concepts/wheel-legged-biped.md)
- [tita_rl](../entities/tita-rl.md)
- [wheel_legged_genesis](../entities/wheel-legged-genesis.md)
- [Isaac-RL-Two-wheel-Legged-Bot](../entities/isaac-rl-two-wheel-legged-bot.md)
- [Locomotion](./locomotion.md)
- [Loco-Manipulation](./loco-manipulation.md)
- [Whole-Body Control](../concepts/whole-body-control.md)
- [MUJICA（轮足多技能统一控制）](../entities/paper-mujica-wheel-legged-multi-skill.md)
- [AWARE（轮足高动态反射式避障）](../entities/paper-aware-wheeled-legged-reflexive-evasion.md)
- [仿生多模态机器人综述（Science Robotics 2026）](../entities/paper-bioinspired-multimodal-robotics.md)

## 参考来源

- [X2-N: A Transformable Wheel-legged Humanoid Robot with Dual-mode Locomotion and Manipulation](../../sources/papers/x2n_transformable.md)
- [MUJICA（arXiv:2605.13058）](../../sources/papers/mujica_arxiv_2605_13058.md)
- [AWARE（arXiv:2604.23761）](../../sources/papers/aware_arxiv_2604_23761.md)
- [Bioinspired multimodal robotics（Science Robotics 2026）](../../sources/papers/bioinspired_multimodal_robotics_scirobotics_2026.md)
- [tita_rl](../../sources/repos/tita_rl.md)
- [wheel_legged_genesis](../../sources/repos/wheel_legged_genesis.md)
- [Isaac-RL-Two-wheel-Legged-Bot](../../sources/repos/isaac_rl_two_wheel_legged_bot.md)

## 推荐继续阅读

- [轮腿四足概念页](../concepts/wheel-legged-quadruped.md) 与 [轮腿双足概念页](../concepts/wheel-legged-biped.md)
- [X2-N（arXiv:2604.21541）](https://arxiv.org/abs/2604.21541) 与 [AWARE（arXiv:2604.23761）](https://arxiv.org/abs/2604.23761)
