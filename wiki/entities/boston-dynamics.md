---
type: entity
tags: [robot, hardware, humanoid, quadruped, industry, mit]
status: complete
updated: 2026-12-10
related:
  - ./nvidia-isaac-lab-spot-locomotion-sim2real.md
  - ./benjamin-katz.md
  - ./mit-mini-cheetah.md
  - ./humanoid-robot.md
  - ./boston-dynamics-atlas-13dof-hand.md
  - ./quadruped-robot.md
  - ./tesla-optimus.md
  - ../queries/humanoid-robot-data-collection-landscape.md
  - ./paper-autonomous-spot-nebula-exploration.md
  - ./paper-spot-rl-distributional-sim2real.md
  - ./patent-boston-dynamics-legged-control-stack.md
  - ./paper-zest.md
  - ../tasks/locomotion.md
  - ../concepts/whole-body-control.md
  - ../methods/model-predictive-control.md
sources:
  - ../../sources/papers/humanoid_hardware.md
  - ../../sources/blogs/leoinai_humanoid_robot_datacollection_2026-09-06.md
  - ../../sources/blogs/boston_dynamics_robot_hands_modern_ai_real_work.md
original: ../../sources/blogs/leoinai_humanoid_robot_datacollection_2026-09-06.md
summary: "Boston Dynamics 是全球足式机器人的领军企业，旗下的 Atlas 和 Spot 分别定义了人形与四足机器人的最高动态性能标准。其基于解析动力学的模型预测控制（MPC）与全身控制（WBC）技术栈至今仍是行业标杆。"
---

# Boston Dynamics（波士顿动力）

## 一句话定义

**Boston Dynamics** 是一家专注于高动态足式机器人（Spot、全电 Atlas）与仓储移动操作平台（Stretch）的头部机器人工程企业。

**Boston Dynamics** 是一家全球顶尖的机器人工程公司，以其在足式机器人运动控制、平衡和动力学领域的卓越成就而闻名。从 1992 年从 MIT 的 Leg Laboratory 独立至今，它先后推出了 BigDog, Cheetah, LS3, Atlas 和 Spot 等一系列划时代的机器人产品，极大地推动了腿足式机器人（Legged Robotics）从学术理论向实际工程部署的演进。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| MPC | Model Predictive Control | 滚动时域内优化控制序列的预测控制 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制基础设施 |
| QP | Quadratic Programming | 将 WBC/控制问题写成二次规划的标准求解形式 |
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |
| VLA | Vision-Language-Action | 视觉-语言-动作多模态基础策略方向 |
| Locomotion | Robot Locomotion | 足式/人形等无轮移动能力的总称 |

## 为什么重要

在人形控制、四足机动感知与仓储末端作业三条线均具备工业部署原型，是学术界对标「经典优化控制→仿真 RL 与遥操作全身策略融合」的关键工程标尺。

### 代表性产品

### 1. Atlas (人形机器人)
Atlas 是世界上最先进的人形机器人之一，代表了双足机器人动态性能的巅峰。
- **液压版 (Legacy Hydraulic Atlas)**：拥有 28 个液压关节。借助液压系统极高的功率密度（Power Density），它实现了跑酷、后空翻、跳跃等人类级别的灵巧和高爆发力动作。在控制层面，液压版 Atlas 采用了极其先进的 **全身控制 (Whole-Body Control, WBC)** 和 **模型预测控制 (Model Predictive Control, MPC)**。通过在极短的控制周期内求解带有接触力约束的二次规划（QP）问题，Atlas 展现出了惊人的扰动恢复能力。
- **全电版 (All-Electric Atlas)**：2024 年，波士顿动力宣布停产液压版，转向全新的全电驱动 Atlas。全电版弃用了复杂的液压泵和管路，转向基于高转矩密度电机的设计。全电版的设计更加极简，关节的旋转范围甚至超越了人类关节的物理极限（例如大腿可以 360 度旋转），这预示着人形机器人从“证明动态能力的实验室原型”向“通用多功能工具”的商业化转型。同时，全电版更利于机器学习算法（如 RL 和 VLA）的端到端部署。

### 1.1 Atlas 13-DoF 灵巧手

新一代 Atlas 配套的 13 DoF 直接驱动四指手，面向精细捏取、三点抓握、物体重定位与工具操作；可回驱性和运动学/动力学/接触仿真设计见独立实体页 [Boston Dynamics Atlas 13-DoF 灵巧手](./boston-dynamics-atlas-13dof-hand.md)。

### 2. Spot (四足机器人)
Spot 是全球最成功的商业化足式机器人，广泛应用于工业巡检、测绘和高危环境作业。
- **环境适应性**：其核心竞争力在于极强的环境适应性（如 AutoWalk 自主巡检系统）和极其稳定的步态控制。
- **商业化证明**：Spot 证明了四足机器人能够在工厂、矿区、变电站等结构复杂、障碍众多的真实场景中，以极高的可靠性（MTBF，平均故障间隔时间）连续运行。它不仅是一个硬件平台，更是一个集成了避障、楼梯攀爬、感知与导航的完整机器人产品。
- **研究生态**：第三方 **NeBula 长程地下探索**（[Autonomous Spot](./paper-autonomous-spot-nebula-exploration.md)）与 **Spot RL Researcher Kit + Isaac Lab** 展示 **任务级自主** 与 **低层数据驱动控制** 两条研究线——入门部署见 [Isaac Lab Spot locomotion 教程](./nvidia-isaac-lab-spot-locomotion-sim2real.md)，高性能/标定见 [分布距离 Sim2Real 论文](./paper-spot-rl-distributional-sim2real.md)；**专利层** 的在线轨迹优化与关节模组集成见 [足式控制专利栈](./patent-boston-dynamics-legged-control-stack.md)。

### 3. Stretch (仓储机器人)
Stretch 是一款针对物流搬运设计的非类人机器人。它拥有一个巨大的多自由度机械臂和一个带有吸盘的末端执行器，安装在全向移动底座上。Stretch 展示了波士顿动力将过去在足式平衡中积累的“质心控制”与“动态操作”技术，成功降维并迁移到工业垂直领域的商业能力。

### 4. 遥操作数据采集（产业读法）

LeoInAI Substack（2026-09）将 Boston Dynamics 列为 **VR 遥操作采数** 代表：操作员佩戴 **VR 头显 + 胸/脚追踪器**，同步记录 **egocentric 视角、手部姿态与关节角**，数据在机器人 onboard 落盘以减少同步缝隙。详见 [人形数据采集产业地图](../queries/humanoid-robot-data-collection-landscape.md)。

## 核心原理（技术路线与工程哲学）

1. **基于优化的控制 (Optimization-based Control)**：Boston Dynamics 在过去二十年的长项在于基于解析动力学模型的最优控制算法。Atlas 的平稳运动很大程度上归功于其对 WBC 和接触力摩擦锥（Friction Cone）优化的极致压榨。他们能够在 1000Hz 的频率下实时求解复杂的机器人动力学方程。
2. **高功率密度执行器 (High Power Density Actuators)**：无论是早期的液压驱动器，还是现在的定制全电伺服电机，波士顿动力在执行器硬件和传动机制上的积累始终处于行业第一梯队。
3. **感知与规划集成 (Perception-Action Integration)**：其机器人具备极强的实时环境感知能力，能够通过深度相机和激光雷达动态识别地形（Terrain Adaptation），并在线生成安全的足迹规划（Footstep Planning）与质心轨迹。

## 源码运行时序图

**不适用**：该节点对应公司/硬件平台、商业系统、课程大纲、综述文章或基准平台实体，未归档并审计可独立运行的核心源码入口。

## 工程实践（机制与架构图）

```mermaid
flowchart TD
  Pillars["核心工程哲学"] --> P1["高功率密度执行器（液压 -> 定制全电伺服）"]
  Pillars --> P2["基于优化的控制（1000Hz MPC + WBC QP 求解）"]
  Pillars --> P3["感知与规划集成（深度相机 / LiDAR + 足迹与质心规划）"]
  P1 --> Atlas["Atlas（液压 -> 全电人形 + 13-DoF 灵巧手；ZEST RL 对照）"]
  P2 --> Atlas
  P3 --> Spot["Spot（AutoWalk 巡检 + NeBula / Spot RL 研究生态）"]
  P2 --> Stretch["Stretch（全向移动底座 + 机械臂吸盘仓储搬运）"]
  Teleop["VR 遥操作采数（头显 + 胸/脚追踪器 onboard 落盘）"] --> Atlas
```

## 局限与风险（行业地位与未来挑战）

如果说 Unitree 等公司通过供应链优势推动了足式机器人的“平民化”和“普及化”，那么 Boston Dynamics 则始终在探索“**机器人动态性能的物理极限**”。

在深度学习和强化学习（RL）爆发的今天，波士顿动力经典的“模型驱动（Model-based）”路线面临着数据驱动（Data-driven）路线的挑战。虽然其在人工智能（特别是大模型和模仿学习端到端控制）方面的 PR 相对低调，但其底层极其扎实的运控算法和硬件平台，仍是当前所有 RL 从业者试图超越的物理标杆。[ZEST](./paper-zest.md)（与 RAI Institute 合作，*Science Robotics* 2026）是其公开的 RL 对照：同一套极简模仿配方在全电 Atlas 上做出战术爬行/地板舞，并在仿真里对比自家全身 MPC——干净步行两者接近，多接触与脏接触标注技能则 RL 更能做完。

Dynamic Creatures 是 Boston Dynamics 的官方酒店与娱乐合作伙伴，正在开发面向游客互动的角色机器人；其 Hugo 原型与 SnowJay 平台资料见[独立实体页](./dynamic-creatures-hugo.md)。这类角色机器人属于合作伙伴的产品路线，不应与 Boston Dynamics 自有 Spot / Atlas 机型混为一谈。

## 关联页面
- [Dynamic Creatures Hugo 与 SnowJay](./dynamic-creatures-hugo.md)
- [Boston Dynamics Atlas 13-DoF 灵巧手](./boston-dynamics-atlas-13dof-hand.md)
- [四足机器人](./quadruped-robot.md)
- [人形机器人 (Humanoid Robot)](./humanoid-robot.md)
- [Autonomous Spot / NeBula 探索](./paper-autonomous-spot-nebula-exploration.md)
- [Spot RL 分布距离 Sim2Real](./paper-spot-rl-distributional-sim2real.md)
- [ZEST（论文实体）](./paper-zest.md) — RAI × BD：异构参考零样本上 Atlas / Spot（Science Robotics 2026；未开源）
- [BD 足式控制专利栈](./patent-boston-dynamics-legged-control-stack.md)
- [Locomotion 任务](../tasks/locomotion.md)
- [Whole-Body Control (WBC)](../concepts/whole-body-control.md)
- [Model Predictive Control (MPC)](../methods/model-predictive-control.md)
- [人形数据采集产业地图](../queries/humanoid-robot-data-collection-landscape.md)

## 参考来源
- [leoinai_humanoid_robot_datacollection_2026-09-06](../../sources/blogs/leoinai_humanoid_robot_datacollection_2026-09-06.md)
- Boston Dynamics 官方网站与技术博客。
- Kuindersma, S., et al. (2016). *Optimization-based locomotion planning, estimation, and control design for the atlas humanoid*.
- [sources/papers/humanoid_hardware.md](../../sources/papers/humanoid_hardware.md)
- [sources/blogs/boston_dynamics_robot_hands_modern_ai_real_work.md](../../sources/blogs/boston_dynamics_robot_hands_modern_ai_real_work.md)

## 推荐继续阅读

- [Boston Dynamics Atlas 13-DoF 灵巧手](./boston-dynamics-atlas-13dof-hand.md) 与 [官方技术博客](https://bostondynamics.com/blog/robot-hands-for-modern-ai-and-real-work/)
- [Boston Dynamics 足式机器人专利摘录](../../sources/patents/boston_dynamics_legged_robot_patents.md)
- [Autonomous Spot 论文摘录（arXiv:2010.09259）](../../sources/papers/autonomous_spot_arxiv_2010_09259.md)
- [Spot RL 论文摘录（arXiv:2504.17857）](../../sources/papers/spot_rl_distributional_sim2real_arxiv_2504_17857.md)
- [ZEST / Embodied skill transfer](../../sources/papers/zest.md)
