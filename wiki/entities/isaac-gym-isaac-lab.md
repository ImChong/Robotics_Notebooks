---
type: entity
status: complete
original:
  - ../../sources/papers/isaac_lab_reading_arxiv_2511_04831.md
sources:
  - ../../sources/repos/isaac_gym_isaac_lab.md
  - ../../sources/repos/isaac_sim.md
  - ../../sources/repos/isaac_lab.md
  - ../../sources/repos/isaac_gym.md
  - ../../sources/courses/nvidia_sim_to_real_so101_isaac.md
  - ../../sources/courses/nvidia_getting_started_isaac_lab.md
  - ../../sources/papers/simulation_tools.md
summary: "Isaac Gym / Isaac Sim / Isaac Lab 三代 NVIDIA 仿真与学习产品总览：Gym 为 legacy GPU RL；Sim 为 Omniverse 仿真底座；Lab 为当前官方学习框架。"
updated: 2026-12-11
tags: [nvidia]
---

# Isaac Gym / Isaac Sim / Isaac Lab

**Isaac Gym**、**Isaac Sim** 与 **Isaac Lab** 是 NVIDIA 机器人仿真与学习生态里需要分开理解的三个产品节点。

## 一句话定义

- **[Isaac Gym](./isaac-gym.md)**：早期独立的 GPU 加速机器人 RL 仿真框架，主打大规模并行训练（已 deprecated）。
- **[Isaac Sim](./isaac-sim.md)**：基于 Omniverse / OpenUSD 的机器人仿真应用与底座（物理、传感器、SDG、ROS 2 SIL）。
- **[Isaac Lab](./isaac-lab.md)**：当前官方主推的 robot learning 框架，**跑在 Isaac Sim 之上**，用于 RL / IL、locomotion、manipulation 与 sim2real。

一句话说白了：

> 读 2021–2024 旧论文会不断遇到 Gym；做场景 / 传感器 / SIL 看 Sim；搭现在的训练栈优先 Lab。

> **本页是三代产品的总览 / 对比枢纽。** 各产品的运行时序图与核心类图在独立实体页：
> - [Isaac Gym](./isaac-gym.md) — legacy GPU RL 仿真
> - [Isaac Sim](./isaac-sim.md) — Omniverse 仿真底座
> - [Isaac Lab](./isaac-lab.md) — 当前学习框架

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Isaac Gym | NVIDIA Isaac Gym | GPU 并行刚体仿真（PhysX）训练环境（legacy） |
| Isaac Sim | NVIDIA Isaac Sim | Omniverse 机器人仿真应用 / 底座 |
| Isaac Lab | NVIDIA Isaac Lab | 基于 Isaac Sim 的机器人学习框架 |
| RL | Reinforcement Learning | 大规模并行 PPO 等训练的主场景 |
| USD | Universal Scene Description | Sim / Lab 共享场景与资产格式 |
| GPU | Graphics Processing Unit | 数千环境并行仿真的算力基础 |

## 先说结论

- **Isaac Gym** 已是 deprecated / legacy；官方建议迁移到 **Isaac Lab**。
- **Isaac Sim ≠ Isaac Lab**：Sim 是仿真底座，Lab 是学习框架。
- **Isaac Sim ≠ Isaac Gym 改名**：产品线与 API 都不同。

正确心态：

> **理解 Gym 的历史地位；用 Sim 做高保真仿真与栈联调；新实验训练优先 Lab。**

## 为什么重要

- 2021–2024 年的大量 locomotion / manipulation 论文基于 Isaac Gym，当下新工作基于 Isaac Lab，不分清三者就读不懂复现路径。
- Isaac Lab 技术报告（arXiv:2511.04831）把 Isaac Lab 定位为 Isaac Gym 的“自然继任者”：在 Isaac Sim 上结合 PhysX 与 RTX 渲染，以 USD 为核心数据层，GPU 端到端交互回路避免 CPU-GPU 频繁拷贝，对大 batch on-policy RL 尤其有利。

## 核心原理

- **分层关系**：Isaac Sim 提供 USD + PhysX + RTX 渲染底座；Isaac Lab 在其上提供执行器 / 传感器 / 控制器 / 遥操作 / 任务框架；Isaac Gym 是不依赖 Omniverse 的旧一代独立框架。
- **接口差异**：Isaac Gym 手工索引原始状态缓冲；Isaac Lab 经 OmniPhysics Tensor API 用 prim 路径通配（如 `/World/envs/*/Robot`）构造视图，第一维为环境数。
- **任务框架**：Manager-Based（把 MDP 拆成 observation / action / reward / termination 等管理器）与 Direct（单类手写，对齐 Isaac Gym 范式）两种写法。
- 以上均据论文 §2–§3 摘录，详见 [通读档案](../../sources/papers/isaac_lab_reading_arxiv_2511_04831.md)。

## 三代关系总图

```mermaid
flowchart TB
  subgraph legacy["旧一代 · legacy"]
    IG[Isaac Gym\nGPU 物理 + tensor API]
    IGE[IsaacGymEnvs]
    LG[legged_gym]
    IG --> IGE
    IG --> LG
  end
  subgraph current["当前主线 · active"]
    SIM[Isaac Sim\nOmniverse / USD 底座]
    LAB[Isaac Lab\n学习框架]
    SIM --> LAB
  end
  IGE -->|官方迁移| LAB
  IG -.->|能力后继| LAB
  LAB --> APP[RL / IL / locomotion / manipulation]
  SIM --> SIL[传感器 / SDG / ROS 2 SIL]
```

### 不是简单的版本号关系

| 说法 | 是否成立 |
|------|----------|
| Isaac Gym 2.0 = Isaac Lab | 否 |
| Isaac Sim = Isaac Lab | 否 |
| Isaac Lab 依赖 Isaac Sim | 是 |
| Gym 与 Sim 是同一 API 的前后代 | 否 |

### 研究语境里的分工

- **2021–2024 baseline**：大量足式 / 人形 RL 仍写在 Isaac Gym / IsaacGymEnvs / legged_gym。
- **现在新项目**：训练环境优先 Isaac Lab；需要渲染、传感器、ROS 2 或资产工作台时显式使用 Isaac Sim。

## 各产品解决什么问题（速查）

| 产品 | 核心问题 | 独立页 |
|------|----------|--------|
| Isaac Gym | 单卡大规模并行 RL 采样（状态型为主） | [isaac-gym.md](./isaac-gym.md) |
| Isaac Sim | 高保真场景、传感、SDG、SIL | [isaac-sim.md](./isaac-sim.md) |
| Isaac Lab | 可维护的 RL/IL 环境与训练工作流 | [isaac-lab.md](./isaac-lab.md) |

细节（类图、源码运行时序图、迁移注意）请进入上表独立页，本页不重复展开实现级 API。

## 常见搭配

```mermaid
flowchart LR
  subgraph old["经典旧栈"]
    IG[Isaac Gym] --> IGE[IsaacGymEnvs]
    IG --> LG[legged_gym]
    IGE --> PPO1[PPO / rl-games]
    LG --> PPO1
  end
  subgraph new["当前推荐栈"]
    SIM[Isaac Sim] --> LAB[Isaac Lab]
    LAB --> REG[任务 / 环境注册]
    REG --> APP[RL / IL / manip / loco]
  end
  old -.->|迁移| new
```

## 它和当前项目主线的关系

### 和 Reinforcement Learning 的关系

三者都是 RL 的「基础设施层」不同切片，不是算法本身。见：[Reinforcement Learning](../methods/reinforcement-learning.md)

### 和 Locomotion 的关系

人形 / 足式 locomotion 的训练环境与 benchmark 平台。见：[Locomotion](../tasks/locomotion.md)

### 和 Sim2Real 的关系

提供仿真训练与 domain randomization 工作台；成功还取决于状态估计、系统辨识、执行器建模等。见：[Sim2Real](../concepts/sim2real.md)。现场 / 驾驶日志的照片级背景可走 [NuRec](./nvidia-nurec.md) USDZ（Isaac `OmniNuRecVolumeAPI`）；秒级驾驶初始化见 [Instant NuRec](./paper-instant-nurec.md)。

### 和 Domain Randomization 的关系

Gym 时代就强调大规模随机化；Lab / Sim 延续并扩展到视觉与传感器。见：[Domain Randomization](../concepts/domain-randomization.md)

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant U as 教程 CLI
  participant L as AppLauncher
  participant A as SimulationApp
  participant S as SimulationContext
  U->>L: 以命令行参数加载应用
  L->>A: 启动 Isaac Sim 应用
  U->>S: 创建 SimulationCfg 和 SimulationContext
  U->>S: reset 初始化仿真
  loop simulation_app.is_running
    U->>S: step 推进并渲染
  end
  U->>A: close 关闭应用
```

以 Isaac Lab 的空场景教程定位应用生命周期。其配置用 Isaac Sim，本图仅覆盖教程入口与 Python 层。

> 核对依据（2026-12-07，静态阅读）：[`isaac-sim/IsaacLab@b3948171`](https://github.com/isaac-sim/IsaacLab/tree/b394817136b0411788b3498fe132b548298e7e73) 的 [`scripts/tutorials/00_sim/create_empty.py`](https://github.com/isaac-sim/IsaacLab/blob/b394817136b0411788b3498fe132b548298e7e73/scripts/tutorials/00_sim/create_empty.py)、[`source/isaaclab/isaaclab/app/app_launcher.py`](https://github.com/isaac-sim/IsaacLab/blob/b394817136b0411788b3498fe132b548298e7e73/source/isaaclab/isaaclab/app/app_launcher.py)、[`source/isaaclab/isaaclab/sim/simulation_context.py`](https://github.com/isaac-sim/IsaacLab/blob/b394817136b0411788b3498fe132b548298e7e73/source/isaaclab/isaaclab/sim/simulation_context.py)。

## 常见误区

1. **以为 Isaac Gym 还是官方主线** — 否，legacy。
2. **以为 Isaac Sim 就是 Lab** — 否，底座 vs 学习框架。
3. **以为换成 Lab 旧经验全作废** — 否，reward / DR / 任务构造大量可迁移。
4. **以为选对仿真器 sim2real 就稳** — 否，还要状态估计、系统辨识、执行器与延迟。

## 推荐使用建议

| 你的目标 | 建议入口 |
|----------|----------|
| 初学 / 新项目 | 直接 [Isaac Lab](./isaac-lab.md)，需要时补 [Isaac Sim](./isaac-sim.md) |
| 复现 2021–2024 论文 | 读懂 [Isaac Gym](./isaac-gym.md) / legged_gym，并了解迁 Lab 路径 |
| 传感器 / ROS 2 / 合成数据 | 以 [Isaac Sim](./isaac-sim.md) 为主 |

## 工程实践

- 新项目直接用 Isaac Lab，内置 SKRL、RSL-RL、RL-Games、SB3、Ray，遵循 Gymnasium API。
- 论文报告：8 GPU、16384 环境下 DextrAH 教师任务超 90 万 FPS，近似线性扩展；Direct 比 Manager-Based 平均快约 3.53%（Anymal 粗糙地形），大规模或感知主导时差距可忽略。
- 域随机化：物理参数多可运行时修改但需经 CPU API；网格尺度 / 碰撞体仅能在仿真开始前改。
- 旧 Isaac Gym 代码迁移见本页迁移指南链接；视觉任务注意 USD-Camera 并行超过 48 个会 OOM，应改用 Tiled 相机。

## 局限

- 论文无统一的与 MuJoCo / Genesis / ManiSkill 的横向速度对比，选型需另查。
- 管理器层有 CPU 编排与 kernel 启动开销；感知任务因渲染吞吐明显更低；存在 CPU 瓶颈。
- Direct-GPU API 只能直接读写状态与控制，质量、摩擦等参数仍走 CPU API。
- Newton 后端集成目前仅在实验分支，仅覆盖部分环境（论文 §7）。
- 推断：Isaac Gym 已 deprecated，不再适合作为新项目基础。

## 继续深挖入口

- [Simulation](../../references/repos/simulation.md)
- [RL Frameworks](../../references/repos/rl-frameworks.md)
- [Robotic World Model（ETH RSL）](./robotic-world-model-eth-rsl.md)
- [Newton Physics](./newton-physics.md)

## 推荐继续阅读

- [机器人论文阅读笔记：Isaac Lab GPU Simulation](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/03_High_Impact_Selection/Isaac_Lab_GPU_Simulation/Isaac_Lab_GPU_Simulation.html)
- NVIDIA Isaac Gym：<https://developer.nvidia.com/isaac-gym>
- Isaac Sim 文档：<https://docs.isaacsim.omniverse.nvidia.com/latest/index.html>
- Isaac Lab 文档：<https://isaac-sim.github.io/IsaacLab/v2.1.0/>
- Isaac Lab 迁移指南：<https://isaac-sim.github.io/IsaacLab/v1.0.0/source/migration/index.html>

## 参考来源

- Makoviychuk et al., *Isaac Gym* (2021)
- **ingest 档案：** [sources/repos/isaac_gym_isaac_lab.md](../../sources/repos/isaac_gym_isaac_lab.md)
- **ingest 档案：** [sources/repos/isaac_sim.md](../../sources/repos/isaac_sim.md)、[isaac_lab.md](../../sources/repos/isaac_lab.md)、[isaac_gym.md](../../sources/repos/isaac_gym.md)
- **ingest 档案：** [sources/courses/nvidia_sim_to_real_so101_isaac.md](../../sources/courses/nvidia_sim_to_real_so101_isaac.md)
- **ingest 档案：** [sources/courses/nvidia_getting_started_isaac_lab.md](../../sources/courses/nvidia_getting_started_isaac_lab.md)

## 关联页面

- [Isaac Gym](./isaac-gym.md)
- [Isaac Sim](./isaac-sim.md)
- [Isaac Lab](./isaac-lab.md)
- [Cartpole 问题](../concepts/cartpole.md) — Lab Quickstart 教学任务 `Isaac-Cartpole-v0`
- [NVIDIA Omniverse](./nvidia-omniverse.md)
- [NVIDIA SO-101 Sim2Real 实验 workflow](./nvidia-so101-sim2real-lab-workflow.md)
- [NVIDIA Getting Started With Isaac Lab](./nvidia-getting-started-isaac-lab.md) — 官方 RL 入门四模块
- [legged_gym](./legged-gym.md)
- [MuJoCo](./mujoco.md)
- [MuJoCo vs Isaac Sim](../comparisons/mujoco-vs-isaac-sim.md)
- [MuJoCo vs Isaac Lab](../comparisons/mujoco-vs-isaac-lab.md)
- [Newton Physics](./newton-physics.md)
- [Genesis](./genesis-sim.md)
- [UniLab](./unilab.md)
- [PyTorch](./pytorch.md)
- [Video2DoorTraversal（论文实体）](./paper-video2door-traversal.md) — 专家轨迹在 Isaac Gym 50 Hz 并行采集后再训 ArticuACT（arXiv:2608.20251）
- [NVIDIA Omniverse NuRec](./nvidia-nurec.md) — 真实场景 USDZ 体积导入 Sim / Lab
- [Instant NuRec](./paper-instant-nurec.md) — AV 日志前向 3DGS，可作 NuRec 精修种子
- [Telekinesis RLbotics](./telekinesis-rlbotics.md) — 跨 Gymnasium/mjlab/Isaac Lab 的 YAML 驱动 PPO 与 ONNX 部署

## 一句话记忆

> Gym 是旧一代 GPU RL 仿真；Sim 是 Omniverse 仿真底座；Lab 是当前官方学习主线。读旧工作懂 Gym，做仿真与 SIL 用 Sim，做新训练优先 Lab。
