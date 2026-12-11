---

type: method
status: complete
title: Chasing Autonomy Pipeline
tags: [robot-learning, humanoid, locomotion, reinforcement-learning, sim2real, motion-retargeting, unitree]
sources:
  - ../../sources/papers/chasing_autonomy.md
  - ../../sources/papers/sprint_arxiv_2605_28549.md
original: ../../sources/papers/chasing_autonomy.md
summary: "一种结合硬约束动态重定向与控制引导强化学习的流水线，利用单一人类演示实现高性能的人形机器人跑步与避障。"
updated: 2026-12-11
---

# Chasing Autonomy Pipeline

**Chasing Autonomy Pipeline** 是由加州理工学院和 Unitree 团队（Olkin et al., 2026）提出的一套使人形机器人能够高性能奔跑的系统框架。它有效衔接了人体动作重定向（Motion Retargeting）与强化学习（RL），利用单一的人类演示动作生成高质量的参考库，并在真实世界上实现了快速、具有环境避障能力的跑步。同组后续工作 [Generate, Track, Improve](../entities/paper-generate-track-improve.md)（arXiv:2609.31577）把 **动态优化 clip 库 + CLF-RL 跟踪** 扩展到 **双深度 flow matching 生成器** 与 **AWR 生成器微调**，覆盖走跑跳箱与户外楼梯等多技能感知 locomotion。

## 一句话定义

**通过带物理硬约束的动态优化从单一人类演示生成周期性可行参考库，并用目标条件 + CLF 控制引导强化学习实现可控高速奔跑与自主避障。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |
| Retargeting | Motion Retargeting | 将人体/动物动作映射到目标机器人骨架 |
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |
| Reward | Reward Function | 塑造强化学习策略行为的标量反馈 |
| LiDAR | Light Detection and Ranging | 激光雷达，地形感知与建图主传感器 |
| G1 | Unitree G1 Humanoid | 宇树入门级教育科研人形平台 |
| Locomotion | Robot Locomotion | 足式/人形等无轮移动能力的总称 |

## 为什么重要

- **打通「能跑」到「可被规划器指挥地跑」：** 传统 mimic RL 往往只能回放单段动作，难以响应上层避障与路径追踪指令；本文证明「硬约束动态优化参考 + 目标条件 CLF-RL」同时兼顾类人高速步态（3.3 m/s）与速度/航向可控性（~2 m/s 室外避障）。
- **降低对大规模动捕库的依赖：** 从单一奔跑示教出发，按步态周期和速度索引合成多速度参考库，避免为每个速度档位重新采集人类动捕。

## 核心原理与核心理念

该框架的核心洞见是：通过**带有硬约束的动态优化**处理人体动作数据，比直接进行运动学重定向能提供更好的 RL 训练参考（Reference Library）；在强化学习阶段，**目标条件（Goal-conditioned）和控制引导（Control-guided）的奖励结构**（CLF tracking + decrescent penalty）对于在真实环境中实现稳定的高动态运动（如跑步）至关重要。

## 主要技术路线

该系统包含三个核心阶段：

```mermaid
flowchart LR
  H["单一人类奔跑演示"] --> S1["阶段 1: 带硬约束动态优化重定向<br/>(符合动力学与关节限位的参考库)"]
  S1 --> S2["阶段 2: 目标条件与控制引导 RL<br/>(跟踪参考 + 响应速度指令)"]
  S2 --> S3["阶段 3: LiDAR / 视觉感知规划集成<br/>(Unitree G1 室外实时避障 3.3 m/s)"]
```

```text
单一人类运动演示 (Single Human Demonstration)
          ↓
阶段1：带硬约束的动态优化重定向 (Dynamic Retargeting with Hard Constraints)
       - 生成考虑机器人动力学和物理约束的改进周期性参考库
          ↓
阶段2：控制引导的强化学习 (Control Guided RL)
       - 目标条件与控制引导奖励
       - 追踪动态优化的参考数据
          ↓
阶段3：全感知与规划的自主栈集成 (Full Perception and Planning Autonomy Stack)
       - 室外环境避障
       - 真机部署 (Unitree G1)
```

## 关键技术

### 1. 带硬约束的动态重定向 (Dynamic Retargeting)
传统的人体动作重定向往往只考虑运动学映射，导致生成的动作对机器人而言可能不符合物理规律或动力学约束。该方法使用带有硬约束的优化例程，不仅完成运动学映射，还确保生成的周期性参考库符合机器人的硬件限制和动力学可行性。

### 2. 控制引导与目标条件奖励 (Control Guided Reward)
研究表明，不仅参考动作的质量重要，奖励函数的结构也直接影响速度追踪的效果。通过在 RL 训练中引入目标条件和控制层面的引导，策略不仅能更好地模仿参考动作，还能更稳健地响应上层速度指令。

### 3. 可控性与自主感知集成 (Controllability & Autonomy)
该控制策略不仅用于回放单一动作，还能无缝接入上层的感知与规划栈中。在硬件部署中，机器人能够根据 LiDAR 或视觉感知生成的实时目标，动态调整运行速度和方向，实现室外环境中的自主避障奔跑。

## 性能表现

- **高速度**：在 Unitree G1 硬件上实现了高达 3.3 m/s 的奔跑速度。
- **高耐力与鲁棒性**：成功在现实室外环境中穿越数百米。
- **完全自主的避障奔跑**：在全感知与规划栈的支持下，机器人能够实时避障并保持高速移动（论文 Fig. 6 展示室外约 2 m/s 前进避障）。

## 工程实践

- **策略部署与观测接口：** 基于 IsaacLab / IsaacSim 与 RSL-RL 非对称 Actor-Critic（三层 ELU MLP），策略观测不含参考运动（便于真机部署），critic 接收末端/基座线速度与参考轨、二值接触等特权信息；策略 **50 Hz** 输出关节角目标给过阻尼高频 PD 控制器以抑制真机高频抖振。
- **走/跑模态切换初始化：** 奔跑策略覆盖 1.1–3.7 m/s，并在 40% 环境上从最快行走参考（1 m/s）状态复位，显式训练走→跑（以及步行策略里的跑→走）过渡。
- **与上层导航耦合缓解分布偏移：** 训练速度指令覆盖开环速度、航向控制及航向/横向位置 P 控制器三组采样，使策略能直接接入感知规划栈；开源代码见 `github.com/Zolkin1/robot_rl`。

## 常见误区或局限

- **误区：** 以为纯靠 RL 就能直接模仿任意原始动捕跑姿——原文消融表明未做动力学硬约束的重定向参考会伤害速度跟踪与鲁棒性。
- **局限：** 奔跑策略针对周期性平地稳态步态与避障验证，未覆盖复杂跃障或上下楼梯（后者由后续工作 *Generate, Track, Improve* 扩展）。

## 关联页面

- [Motion Retargeting (运动重定向)](../concepts/motion-retargeting.md)
- [Humanoid Locomotion (人形移动)](../tasks/humanoid-locomotion.md)
- [Reinforcement Learning (强化学习)](./reinforcement-learning.md)
- [Sim2Real (仿真到现实迁移)](../concepts/sim2real.md)
- [Reward Design (奖励设计)](../concepts/reward-design.md)
- [Unitree G1 (机器人实体)](../entities/unitree-g1.md)
- [SPRINT 竞技冲刺频谱先验](../entities/paper-sprint-humanoid-athletic-sprints.md) — 同平台更高峰值速度的对照路线

## 参考来源
- [Chasing Autonomy: Dynamic Retargeting and Control Guided RL for Performant and Controllable Humanoid Running](../../sources/papers/chasing_autonomy.md)
- [SPRINT（arXiv:2605.28549）](../../sources/papers/sprint_arxiv_2605_28549.md) — 同 G1 极速域对照：频谱先验 + 6 m/s 真机冲刺

## 推荐继续阅读

- [arXiv:2603.25902 原文](https://arxiv.org/abs/2603.25902)
- [robot_rl 开源代码](https://github.com/Zolkin1/robot_rl)
- [Generate, Track, Improve](../entities/paper-generate-track-improve.md) — 同作者组将 CLF-RL 扩展至多技能感知地形通行
