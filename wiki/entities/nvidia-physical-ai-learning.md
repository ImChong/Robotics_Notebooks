---
type: entity
tags: [course, nvidia, isaac, omniverse, openusd, physical-ai, sim2real]
status: complete
updated: 2026-12-10
related:
  - ./nvidia-gr00t-e2e-g1-workflow.md
  - ./nvidia-so101-sim2real-lab-workflow.md
  - ./nvidia-getting-started-isaac-lab.md
  - ./nvidia-learn-openusd.md
  - ./nvidia-brev.md
  - ./isaac-launchable.md
  - ./nvidia-gtc.md
  - ./nvidia-omniverse.md
  - ./isaac-gym-isaac-lab.md
  - ./isaac-sim.md
  - ./isaac-lab.md
  - ../concepts/software-in-the-loop.md
  - ./lerobot.md
  - ../concepts/sim2real.md
sources:
  - ../../sources/sites/nvidia-physical-ai-learning.md
  - ../../sources/sites/nvidia-robotics-fundamentals-playlist.md
  - ../../sources/sites/nvidia-gtc.md
  - ../../sources/courses/nvidia_gr00t_e2e_g1_workflow.md
  - ../../sources/courses/nvidia_sim_to_real_so101_isaac.md
  - ../../sources/courses/nvidia_getting_started_isaac_lab.md
  - ../../sources/courses/nvidia_learn_openusd.md
  - ../../sources/sites/nvidia-isaac-sim-sil-tutorial.md
original: ../../sources/sites/nvidia-physical-ai-learning.md
summary: "NVIDIA Physical AI Learning 是官方免费自学门户，索引 Isaac Lab 入门四模块课、SO-101 操作臂 Sim2Real、OpenUSD 与医疗机器人等动手路径，并对接 Brev 云 GPU 环境。"
---

# NVIDIA Physical AI Learning

**NVIDIA Physical AI Learning** 是 NVIDIA 面向 **Physical AI**（能感知、推理物理关系、执行动作并适应真实环境的 AI 系统）的 **免费自学课程门户**。它把 Isaac Sim/Lab/ROS、OpenUSD 数字孪生、医疗机器人等主题组织成可独立推进的学习路径，并指向云端 GPU（Brev）与 Omniverse 开发者社区。

## 一句话定义

NVIDIA 官方的 Physical AI 自学路径总入口：按主题选课后，用 Isaac 栈与 OpenUSD 把仿真训练接到真机部署。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |
| AI | Artificial Intelligence | 人工智能 |
| GPU | Graphics Processing Unit | 图形处理器，大规模并行仿真训练的算力基础 |
| Isaac Gym | NVIDIA Isaac Gym | GPU 并行刚体仿真训练环境 |
| Isaac Lab | NVIDIA Isaac Lab | 基于 Omniverse 的机器人学习训练框架 |
| VLA | Vision-Language-Action | 视觉-语言-动作多模态基础策略方向 |
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |
| ROS 2 | Robot Operating System 2 | 机器人系统集成与通信的常用中间件 |
| URDF | Unified Robot Description Format | 统一机器人描述格式 |

## 为什么重要

- **工程主线清晰：** 门户把「仿真 → 数据 → 策略 → 真机」拆成可跟做的模块，比零散博客更适合作为本知识库的 **厂商官方课程锚点**。
- **与仓库已有实体互补：** 本库已有 [Isaac Gym / Isaac Lab](./isaac-gym-isaac-lab.md)、[Omniverse](./nvidia-omniverse.md)、[GR00T-VisualSim2Real](./gr00t-visual-sim2real.md) 等 **研究/产品** 页；本门户页负责 **自学路径选型**，避免把课程目录散落在各实体页脚注里。
- **三条 VLA / RL 动手主线：** [Getting Started With Isaac Lab](./nvidia-getting-started-isaac-lab.md) 走 **RL + manager-based 任务设计**；[SO-101 Sim2Real 实验课](./nvidia-so101-sim2real-lab-workflow.md) 走 **操作臂 VLA + 四类 gap 策略**；[GR00T G1 端到端参考课](./nvidia-gr00t-e2e-g1-workflow.md) 走 **人形 G1 + GR00T 1.7 + 仿真/真机双路径部署**。

## 核心原理：门户内的主要学习路径（摘要）

| 路径 | 侧重 | 与本库关联 |
|------|------|------------|
| GR00T G1 E2E | 人形 G1 manipulation + GR00T 1.7 + Arena/Thor 部署 | [nvidia-gr00t-e2e-g1-workflow](./nvidia-gr00t-e2e-g1-workflow.md) |
| SO-101 Sim2Real | 操作臂 VLA + 四类 gap 策略 | [nvidia-so101-sim2real-lab-workflow](./nvidia-so101-sim2real-lab-workflow.md) |
| Getting Started With Isaac Lab | RL、GPU 并行、manager 任务、三类 sim-to-real 桥接 | [nvidia-getting-started-isaac-lab](./nvidia-getting-started-isaac-lab.md) |
| Getting Started With Isaac Sim | 物理仿真、传感器、**SIL** | [Isaac Sim](./isaac-sim.md)、[Software-in-the-Loop](../concepts/software-in-the-loop.md) |
| Isaac Sim / Isaac Lab 入门 | 仿真与 GPU RL | [Isaac Sim](./isaac-sim.md)、[Isaac Lab](./isaac-lab.md)；总览 [isaac-gym-isaac-lab](./isaac-gym-isaac-lab.md) |
| Omniverse + OpenUSD | 工业数字孪生场景组合 | [nvidia-omniverse](./nvidia-omniverse.md) |
| Isaac ROS | ROS 2 + NITROS 真机感知导航 | [ros2-basics](../concepts/ros2-basics.md) |
| Learn OpenUSD | USD 课纲与认证 | [nvidia-learn-openusd](./nvidia-learn-openusd.md) |

无本地 GPU 时，官方推荐通过 **[Isaac Launchable](./isaac-launchable.md)**（Brev 上预配置 Isaac Lab + Isaac Sim 浏览器环境）或 **[NVIDIA Brev](./nvidia-brev.md)** 自建实例。

```mermaid
flowchart LR
    Funnel["视频导流 (Robotics Fundamentals / GTC On-Demand)"] --> Portal["NVIDIA Physical AI Learning 门户"]
    Portal --> TrackRL["Isaac Lab 入门 (manager-based RL)"]
    Portal --> TrackSO["SO-101 Sim2Real (操作臂 VLA)"]
    Portal --> TrackG1["GR00T G1 E2E (人形操控 + Arena/Thor)"]
    Portal --> TrackOther["Isaac Sim (SIL) / Isaac ROS / OpenUSD"]
    Compute["算力环境 (本地 GPU 或 Brev / Isaac Launchable)"] --> TrackRL & TrackSO & TrackG1 & TrackOther
    TrackRL & TrackSO & TrackG1 & TrackOther --> Real["真机系统部署与验证"]
```

## Robotics Fundamentals 播放列表（营销漏斗）

NVIDIA [Robotics Fundamentals Learning page](https://resources.nvidia.com/en-us-playlist-for-robotics/robotics-1?xs=954362) 是 **resources.nvidia.com** 上的视频/演讲索引（仿真、ROS、机器人学习、Cosmos、Physical AI 愿景等），主 CTA 指向本门户。完整 **GTC On-Demand 播放列表与场次索引** 见 [NVIDIA GTC](./nvidia-gtc.md) 实体。它与 **docs.nvidia.com 可跟做课程** 分工明确：播放列表负责种草，动手课仍在本页下列路径（Isaac Sim/Lab/ROS、SO-101 等）。归档见 [`sources/sites/nvidia-robotics-fundamentals-playlist.md`](../../sources/sites/nvidia-robotics-fundamentals-playlist.md)。

## 源码运行时序图

**不适用**：该节点对应公司/硬件平台、商业系统、课程大纲、综述文章或基准平台实体，未归档并审计可独立运行的核心源码入口。

## 工程实践与局限与风险

- **算力与环境选型：** 无本地工作站 GPU 时优先通过 [Isaac Launchable](./isaac-launchable.md) 或 [NVIDIA Brev](./nvidia-brev.md) 启动云端预配置环境，再对照本机 [Isaac Lab](./isaac-lab.md) 版本锁定分支。
- **局限：** 门户侧重官方推荐路径和快速上手指南，底层的算法超参调优、跨硬件执行器标定及真机安全护栏仍需回到对应任务仓库与论文核对。

## 与「生成式 AI」的边界（课程共性）

门户强调 Physical AI 与纯生成式/对话式 AI 的差异：必须 **感知真实传感器、在物理约束下行动、适应环境变化**。这一边界与 [Sim2Real](../concepts/sim2real.md) 讨论中的「仿真分布 ≠ 真机分布」一致，但课程更偏 **动手验证** 而非理论综述。

## 参考来源

- [NVIDIA Physical AI Learning 门户](../../sources/sites/nvidia-physical-ai-learning.md)
- [Robotics Fundamentals 播放列表](../../sources/sites/nvidia-robotics-fundamentals-playlist.md)
- [GR00T G1 E2E 课程归档](../../sources/courses/nvidia_gr00t_e2e_g1_workflow.md)
- [SO-101 Sim2Real 课程归档](../../sources/courses/nvidia_sim_to_real_so101_isaac.md)
- [Getting Started With Isaac Lab 课程归档](../../sources/courses/nvidia_getting_started_isaac_lab.md)
- [What is Physical AI?（NVIDIA Glossary）](https://www.nvidia.com/en-us/glossary/generative-physical-ai/)

## 关联页面

- [NVIDIA GR00T G1 端到端参考 workflow](./nvidia-gr00t-e2e-g1-workflow.md)
- [NVIDIA SO-101 Sim2Real 实验 workflow](./nvidia-so101-sim2real-lab-workflow.md)
- [NVIDIA Getting Started With Isaac Lab](./nvidia-getting-started-isaac-lab.md)
- [NVIDIA Learn OpenUSD](./nvidia-learn-openusd.md)
- [Isaac Gym / Isaac Lab](./isaac-gym-isaac-lab.md)
- [NVIDIA Brev](./nvidia-brev.md) — 云 GPU 与 Launchable 环境
- [Isaac Launchable](./isaac-launchable.md) — 官方 Isaac Lab+Sim 浏览器 Launchable
- [NVIDIA GTC](./nvidia-gtc.md) — 大会 On-Demand 与机器人播放列表索引
- [NVIDIA Omniverse](./nvidia-omniverse.md)
- [LeRobot](./lerobot.md)
- [Sim2Real](../concepts/sim2real.md)
- [Sim-to-Real Transfer Workflow · Sim2Real 迁移工作流](../methods/sim2real-transfer-workflow.md)：对照 Sim2Real 迁移工作流，系统梳理门户中从 Isaac 仿真训练到 SO-101 及人形真机部署的完整实验路径。
- [机器人策略学习流程 · Robot Policy Learning](../methods/robot-policy-learning.md)：参考机器人策略学习流程，理解 Physical AI 课程中强化学习与模仿学习在观测、动作契约及闭环验证上的共性步骤。

## 推荐继续阅读

- [Physical AI Learning 门户](https://docs.nvidia.com/learning/physical-ai/)
- [Learn OpenUSD 课纲](https://docs.nvidia.com/learn-openusd/latest/index.html)
- [Query：如何缩小 sim2real gap](../queries/sim2real-gap-reduction.md)
