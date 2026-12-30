---
type: entity
code: https://github.com/isaac-sim/IsaacLab
docs: https://isaac-sim.github.io/IsaacLab/v3.1.0/
tags:
- entity
- simulator
- isaac
- isaac-sim
- gpu-simulation
- reinforcement-learning
- sim2real
- nvidia
- paper
- awesome-world-models
- sun254667-wm
status: complete
updated: 2026-12-26
related:
- ./paper-flashnerd.md
- ./nvidia-isaac-lab-spot-locomotion-sim2real.md
- ./nvidia-isaac-lab-ur10e-industrial-assembly-sim2real.md
- ./isaac-lab-default-environments.md
- ./isaac-gym-isaac-lab.md
- ./isaac-sim.md
- ./isaac-gym.md
- ../concepts/implicit-explicit-actuator-modeling.md
- ./robotic-world-model-eth-rsl.md
- ./newton-physics.md
- ./mujoco-warp.md
- ./nvidia-warp.md
- ./mujoco-playground.md
- ./mjlab.md
- ../overview/robot-training-stack-layers-technology-map.md
- ./legged-gym.md
- ../methods/reinforcement-learning.md
- ../concepts/cartpole.md
- ../tasks/locomotion.md
- ../entities/paper-chord-contact-wrench-dexterous-manipulation.md
- ../concepts/sim2real.md
- ./paper-agile-humanoid-loco-manipulation.md
- ./paper-humanoid-touch-dream.md
- ./paper-rl-vs-gc.md
- ../comparisons/rl-vs-geometric-control.md
- ./paper-p3.md
- ./lw-benchhub-tour.md
- ./isaac-lab-arena.md
- ./dexbench.md
- ./nvidia-getting-started-isaac-lab.md
- ./perceptron-isaac-05.md
- ./rsl-rl.md
- ./autodl.md
- ./gpufree.md
- ./stackforce.md
- ./isaac-rl-two-wheel-legged-bot.md
- ./matpool.md
- ./featurize.md
- ./gpushare.md
- ./ai-galaxy.md
- ../comparisons/china-gpu-cloud-platforms.md
- ../comparisons/international-gpu-cloud-platforms.md
- ../entities/awesome-world-models.md
- ../overview/sun-awesome-wm-technology-map.md
- ../methods/generative-world-models.md
- ../methods/model-based-rl.md
- ../tasks/manipulation.md
- ../overview/quadruped-open-source-projects-technology-map.md
original:
- ../../sources/sites/isaac-lab-v310-release-renderers-nerd.md
- ../../sources/sites/isaac-sim-lab-official-docs-20261225.md
- ../../sources/papers/isaac_lab_reading_arxiv_2511_04831.md
sources:
- ../../sources/sites/isaac-lab-v310-release-renderers-nerd.md
- ../../sources/sites/isaac-sim-lab-official-docs-20261225.md
- ../../sources/sites/company-roadmap-date-audit-2026-10-08.md
- ../../sources/papers/isaac_lab_reading_arxiv_2511_04831.md
- ../../sources/repos/isaac_lab.md
- ../../sources/repos/isaac_lab_environments.md
- ../../sources/repos/isaac_sim.md
- ../../sources/courses/nvidia_sim_to_real_so101_isaac.md
- ../../sources/courses/nvidia_getting_started_isaac_lab.md
- ../../sources/papers/simulation_tools.md
- ../../sources/papers/policy_optimization.md
- ../../sources/blogs/wechat_embodied_ai_lab_robot_training_stack_layers_2026.md
- ../../sources/blogs/nvidia_isaac_lab_spot_locomotion_sim2real.md
- ../../sources/blogs/nvidia_isaac_lab_ur10e_industrial_assembly_sim2real.md
- ../../sources/courses/isaac_lab_implicit_explicit_actuators.md
- ../../sources/papers/agile_arxiv_2603_20147.md
- ../../sources/papers/p3_arxiv_2607_25541.md
- ../../sources/repos/wbc_agile.md
- ../../sources/papers/leveling_playing_field_rl_vs_gc_arxiv_2506_17832.md
- ../../sources/repos/rl-vs-gc.md
- ../../sources/repos/isaaclab_arena.md
- ../../sources/blogs/nvidia_isaac_lab_arena_generalist_policy_eval.md
- ../../sources/papers/sun_awesome_wm_2511_04831_isaac-lab-a-gpu-accelerated-simulation-f.md
- ../../sources/papers/sun_awesome_wm_catalog.md
- ../../sources/repos/awesome-world-models.md
- ../../sources/blogs/wechat_guyueju_quadruped_opensource_deep_dive_2026-11-01.md
summary: NVIDIA robot learning 框架，承接 IsaacGymEnvs/Orbit；3.x 主线支持 Isaac Sim PhysX、独立 Newton 与 OvPhysX 后端，覆盖 locomotion、manipulation 与 sim2real。
project_id: isaac-lab
arxiv: '2511.04831'
venue: arXiv 2025
---

# Isaac Lab

**Isaac Lab** 是 NVIDIA 当前官方主推的机器人学习框架，2.x 建立在 **Isaac Sim** 之上，3.x 支持独立后端，用于 robot learning、locomotion、manipulation 和 sim2real 研究。

> **名称消歧：** 本页是 NVIDIA **仿真训练框架**。Perceptron 的开源通才模型也叫 Isaac，见 [Perceptron Isaac 0.5](./perceptron-isaac-05.md)。

## 一句话定义

> Isaac Lab 不是 [Isaac Gym](./isaac-gym.md) 的 API 换皮，而是 NVIDIA 当前 robot learning 的官方主线框架：它接住了 IsaacGymEnvs / OmniIsaacGymEnvs / Orbit 用户，跑在更完整的 [Isaac Sim](./isaac-sim.md) 生态上。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |
| Isaac Lab | NVIDIA Isaac Lab | 基于 Omniverse 的机器人学习训练框架 |
| Isaac Gym | NVIDIA Isaac Gym | GPU 并行刚体仿真训练环境 |
| API | Application Programming Interface | 应用程序编程接口 |
| GPU | Graphics Processing Unit | 图形处理器，大规模并行仿真训练的算力基础 |
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |
| IL | Imitation Learning | 从专家演示学习策略，奖励难定义时的主路线 |
| DR | Domain Randomization | 训练时随机化仿真参数以提升跨域鲁棒迁移 |
| Locomotion | Robot Locomotion | 足式/人形等无轮移动能力的总称 |
| PPO | Proximal Policy Optimization | 人形/足式 locomotion 中最常用的 on-policy 策略梯度算法 |
| Teleop | Teleoperation | 人遥操作机器人采集演示数据 |
| legged_gym | Legged Gym | 足式机器人 RL 训练的常用开源框架 |

| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 先说结论

- 如果你要搭**现在的新实验栈**，应该优先看 Isaac Lab。
- 它是 [Isaac Gym](./isaac-gym.md) 这条线的后继者，但**不是简单的版本号升级**。
- 它官方持续维护、文档更系统、迁移路径更明确。

三代产品的整体定位与迁移路径，见综述页：[Isaac Gym / Isaac Sim / Isaac Lab](./isaac-gym-isaac-lab.md)。仿真底座细节见独立实体页：[Isaac Sim](./isaac-sim.md)。

## 为什么它重要

Isaac Lab 之所以是当前主线：

- 它接住了 [Isaac Gym](./isaac-gym.md) 这条 GPU 并行 RL 的能力路线
- 与 [Isaac Sim](./isaac-sim.md) 生态集成（渲染、传感器、USD 资产）；3.x 支持独立后端，不要求所有运行都启动 Kit
- 官方持续维护、文档更系统、迁移路径更明确
- 对 robot learning / manipulation / locomotion 的支持更现代
- **算法兼容性**：新一代算法如 **BRRL / BPO (2026)** 优先在 Isaac Lab 环境下完成了人形机器人行走等任务的验证，显示了它对现代 RL 研究的良好支撑

## 为什么重要（论文视角）

- **GPU 端到端 + 光追渲染合一**：论文（arXiv 2511.04831）把 Isaac Lab 定位为 Isaac Gym 的继任者——保留"仿真状态直接以 GPU 张量暴露、避免 CPU-GPU 拷贝"的范式，同时加入 RTX 平铺渲染，使"视觉输入的大规模 RL"可行。
- **把分散的最佳实践收进一个框架**：非线性执行器模型、多频率传感器、低层控制器、程序化场景与域随机化，原先各项目重复实现，这里统一提供。
- **规模数据点**：论文报告 8 GPU、16384 环境下 DextrAH 教师任务超 90 万 FPS、Franka 开抽屉超 160 万 FPS（硬件见论文 §4.1）。
- **覆盖面**：同一框架被用于足式、人形全身、导航、装配、灵巧手、医疗与基础模型数据合成（论文 §6，多为作者对第三方工作的转述）。

## 它解决什么问题

Isaac Lab 的目标是提供一套现代化、可维护的 robot learning workflow：

- 提供从旧框架（IsaacGymEnvs / OmniIsaacGymEnvs / Orbit）迁移的官方路径
- 支持训练、迁移、任务定义、环境注册、仿真管理
- 在同一套生态里覆盖 RL、IL、locomotion、manipulation
- Quickstart 默认教学任务是 [Cartpole](../concepts/cartpole.md) 的 `Isaac-Cartpole-v0` / `Isaac-Cartpole-Direct-v0`：同一倒立摆直觉，连续力矩 + GPU 并行，数字不能从 Gymnasium `CartPole-v1` 照搬。官方自学路径见 [Getting Started With Isaac Lab](./nvidia-getting-started-isaac-lab.md)（external template 注册 `Template-Cartpole-v0`，再做 UR10 reach）
- 自带一整套开箱即跑的默认任务（v3.0.0 共 **197** 个注册 ID，覆盖经典控制、操作、装配、足式、移动操作、导航、多旋翼与多智能体）：全量清单与命名法见 [Isaac Lab 默认环境](./isaac-lab-default-environments.md)
- 第三方空中对照：[RL vs GC](./paper-rl-vs-gc.md) 用 Lab **DirectRLEnv** 注册四旋翼 / 固定臂跟踪与接球，在同一奖励与前馈下比较 PPO 与 \(SE(3)\) 几何控制（Isaac Sim 4.2 / Lab 1.4.1；[仓库](https://github.com/PratikKunapuli/rl-vs-gc)）

## 核心类图

对齐官方 Task Design Workflows：`ManagerBased*`（模块化 MDP）与 `Direct*`（单类实现，接近旧 IsaacGymEnvs 心智）：

```mermaid
classDiagram
    class ManagerBasedEnv {
        +cfg ManagerBasedEnvCfg
        +scene InteractiveScene
        +reset()
        +step(action)
    }
    class ManagerBasedRLEnv {
        +reward_manager
        +termination_manager
        +curriculum_manager
        +command_manager
    }
    class DirectRLEnv {
        +_get_observations()
        +_get_rewards()
        +_get_dones()
        +step(action)
    }
    class DirectMARLEnv {
        +multi-agent step API
    }
    class ObservationManager
    class ActionManager
    class RewardManager
    class TerminationManager
    class EventManager
    class InteractiveScene
    class SimulationContext
    ManagerBasedEnv <|-- ManagerBasedRLEnv
    ManagerBasedEnv *-- ObservationManager
    ManagerBasedEnv *-- ActionManager
    ManagerBasedEnv *-- EventManager
    ManagerBasedEnv *-- InteractiveScene
    ManagerBasedRLEnv *-- RewardManager
    ManagerBasedRLEnv *-- TerminationManager
    ManagerBasedEnv --> SimulationContext : Isaac Sim backend
    DirectRLEnv --> SimulationContext : Isaac Sim backend
    DirectMARLEnv --> SimulationContext : Isaac Sim backend
```

## 源码运行时序图

官方仓 [isaac-sim/IsaacLab](https://github.com/isaac-sim/IsaacLab)；典型入口为 `scripts/reinforcement_learning/.../train.py`（或文档中的 AppLauncher + env 注册）。manager-based RL 一步交互如下：

```mermaid
sequenceDiagram
    autonumber
    actor User as 训练脚本
    participant Launch as AppLauncher<br/>启动 Isaac Sim
    participant Env as ManagerBasedRLEnv
    participant Act as ActionManager
    participant Sim as SimulationContext<br/>PhysX 步进
    participant Obs as ObservationManager
    participant Rew as RewardManager
    participant Term as TerminationManager
    participant RL as RSL-RL / rl-games / SKRL

    User->>Launch: 解析配置并启动 Kit
    Launch->>Env: 按 cfg 构造并行环境
    Env->>Env: reset() 初始化 scene / managers
    loop 训练 rollout
        RL->>Env: step(actions)
        Env->>Act: process_actions → 写关节目标
        Env->>Sim: decimation 次物理步进
        Sim-->>Env: 状态 / 传感器 buffer
        Env->>Obs: compute observations
        Env->>Rew: compute rewards
        Env->>Term: compute terminations / truncations
        Env-->>RL: obs, reward, done, info
        RL->>RL: PPO 等参数更新
    end
```

- **复现路径：** 安装匹配版本的 Isaac Sim → clone Isaac Lab → 按文档选 RSL-RL/rl-games/SKRL 后端跑官方任务；从 Gym 迁移见官方 Migration 指南。
- **开源状态：** 训练框架已开源；运行依赖 Isaac Sim（见 [isaac-sim source](../../sources/repos/isaac_sim.md)）。

## 架构与工作流

Isaac Lab 的关键区别在于它**站在 [Isaac Sim](./isaac-sim.md) / Omniverse 之上**，因此除了物理还能给到高保真渲染与传感器仿真：

```mermaid
flowchart TB
  subgraph OV["Omniverse / Isaac Sim 底座"]
    PHYSX[PhysX 物理]
    RENDER[RTX 渲染 + 传感器仿真]
    USD[USD 资产 / 场景]
  end
  subgraph LAB["Isaac Lab"]
    ENVMGR[环境管理器\n任务定义 / 环境注册]
    MDP[MDP 组件\n观测 / 奖励 / 终止 / 事件]
    DR[Domain Randomization\n事件系统]
  end
  PHYSX --> ENVMGR
  RENDER --> ENVMGR
  USD --> ENVMGR
  ENVMGR --> MDP
  DR -.-> MDP
  MDP --> TRAIN[训练后端\nRSL-RL / rl-games / SKRL]
  TRAIN --> POLICY[策略]
  POLICY --> S2R[sim2real 部署]
  POLICY -->|on-policy rollout| MDP
```

## 它的典型特征

- 建立在 **Isaac Sim** 上
- 支持强化学习、模仿学习、locomotion、manipulation
- 提供从旧框架迁移的官方文档
- 有更清晰的任务组织与环境注册方式（manager-based / direct workflow）
- 是 NVIDIA 现在推荐的主线
- 通过事件系统组织 domain randomization

## Agent Skills：把官方工作流提供给编码 Agent

Isaac Lab 仓库还提供面向编码 Agent 的工作流指南。它们是仓库维护的 Markdown 指引，不是运行时 Python 包；技能以 `SKILL.md` 为入口，按 `user/` 与 `developer/` 分组。Codex、Claude 可通过仓库内的原生别名自动发现；其他 Agent 可从技能目录索引按需加载。

v3.0.0-EA 发布说明记录了 **17 个面向用户的技能**，覆盖安装、2.x 迁移、环境搭建、后端选择、Newton 资产准备、训练、调试、传感器/执行器和仿真间策略迁移。

| 技能 | 解决的问题 | 关键核验点 |
|------|------------|------------|
| [RL 训练调试](../../sources/sites/isaac-lab-agent-skills.md)（`debug-rl-training`） | 定位奖励、任务指标、checkpoint 或训练实验异常 | 用最小复现定位环境/奖励/重置/物理/runner/checkpoint；每次只改一个变量，不把 reward 上升等同于任务成功 |
| PhysX ↔ Newton 策略迁移（`isaaclab-transferring-policies-sim-to-sim`） | 验证同一策略跨 Isaac Sim PhysX 与 Newton MJWarp 的迁移 | 固定策略侧环境契约，检查关节/刚体顺序与执行器响应，并评估 PP、PN、NN、NP 四种训练/部署组合 |

官方技能页列出的完整验证任务包括 Franka Lift、G1 rough locomotion 与 ANYmal-D rough locomotion；跨后端成功与否应以具体任务和配置为准，不能据此推断任意策略都能零改动迁移。

## 从 Isaac Gym 迁移过来

Isaac Lab 收敛了之前几条分叉的 NVIDIA robot learning 栈：

```mermaid
flowchart LR
  IGE[IsaacGymEnvs] --> LAB[Isaac Lab]
  OIGE[OmniIsaacGymEnvs] --> LAB
  ORBIT[Orbit] --> LAB
  LAB --> RL[强化学习]
  LAB --> IL[模仿学习]
  LAB --> LOCO[locomotion]
  LAB --> MANIP[manipulation]
```

迁移时**不会全部作废**：训练逻辑、任务构造、reward 设计、DR 思路很多是从 Isaac Gym 时代继承下来的，主要变化在环境注册方式和 API 组织。

## 什么时候优先用 Isaac Lab

如果你：

- 正在搭建新的人形 / 足式 RL 项目
- 想用 NVIDIA 官方当前支持的方案
- 想减少以后迁移成本

那就直接优先 Isaac Lab。

## 它和当前项目主线的关系

### 和 Reinforcement Learning 的关系

Isaac Lab 是 RL 训练的现代「基础设施层」，把环境、观测、奖励、随机化都组织成可注册的组件。

见：[Reinforcement Learning](../methods/reinforcement-learning.md)

### 和 Locomotion 的关系

在人形和足式 locomotion 研究里，它是当前主流的训练环境和 benchmark 平台。

见：[Locomotion](../tasks/locomotion.md)

### 和 Manipulation 的关系

灵巧操作与大规模式仿 benchmark 亦在 Isaac Lab 上落地；NVIDIA [CHORD](./paper-chord-contact-wrench-dexterous-manipulation.md) 在 Lab 上发布 **4,739** 项双手任务库并用 **接触力旋量（CWS）** RL 奖励做 Robotic Grounding，是 [Video to Data](https://nvidia-isaac.github.io/video_to_data/) 管线的训练后端实例。[DexVerse](./paper-dexverse.md)（UNC/HKU/Berkeley，arXiv:2607.08751）则在同一栈上提供 **100** 项模块化 dexterous 任务、**3** 臂 × **6** 手多具身与 **3,180** 条 VR 遥操作多模态示范，用于 IL/VLA 跨任务与视觉泛化评测。RLWRLD × NVIDIA 的 [DexBench](./dexbench.md) 是另一条线：官网给出 **18** 项工业原子任务规格，Isaac Lab-Arena README 将其列为 **coming soon**，截至 2026-08-29 **还不能**当已上架的 Arena 环境用。[Isaac Lab-Arena](./isaac-lab-arena.md) 是 Lab 之上的评测与任务编排扩展（Scene / Embodiment / Task 运行时组装、GPU 大规模并行、LeRobot EnvHub）；[LW BENCHHUB TOUR](./lw-benchhub-tour.md) 则展示 Arena EnvHub 如何把 Lab 2.3.x 厨房任务接到 `lerobot-eval` 做双臂 SmolVLA 闭环（钉 Sim 5.1，补丁不可随意升级）。

见：[Manipulation](../tasks/manipulation.md)

### 和 Sim2Real 的关系

它提供仿真训练和 domain randomization 的主要工作台，但 sim2real 成功与否还取决于状态估计、系统辨识、执行器建模、观测延迟等。执行器层需区分 **implicit**（引擎内 PD，好训但偏理想）与 **explicit**（用户侧算力矩，更贴近真机）；见 [Implicit / Explicit 执行器建模](../concepts/implicit-explicit-actuator-modeling.md)。

见：[Sim2Real](../concepts/sim2real.md)

### 和云 GPU 算力的关系

本地工作站缺多卡或大显存时，可用 GPU 云租开发机跑 Lab 训练；须区分 **headless 训练** 与 **带 GUI 的 Omniverse 仿真**（后者需要带 **RT 核心** 的 GPU 与桌面/Vulkan 镜像）。国内选型见 [国内 GPU 云平台对比](../comparisons/china-gpu-cloud-platforms.md)，国外见 [国外 GPU 云平台对比](../comparisons/international-gpu-cloud-platforms.md)。教育与小整机场景下，[StackForce 工作台](./stackforce.md) 从 URDF/STEP 资产 **导出 SimReady Isaac 训练工程**，并内链 [GPUFree](./gpufree.md) 作为云训练入口之一。

## 常见误区

### 1. 以为 Isaac Lab = Isaac Gym 2.0

不对。它们不是「Isaac Gym 2.0 = Isaac Lab」的版本号关系；Isaac Lab 是基于 [Isaac Sim](./isaac-sim.md) 的新主线框架，架构与生态都不同。详见 [Isaac Gym](./isaac-gym.md)。

### 2. 以为换成 Isaac Lab，旧经验都作废

也不对。训练逻辑、任务构造、reward 设计、DR 思路很多是继承下来的。

### 3. 以为仿真器选对了，sim2real 就稳了

远远不够。状态估计、系统辨识、执行器建模、观测延迟同样关键。

## 核心原理

> 依据论文 arXiv 2511.04831 §2–§3、§5，概括为"一个数据层 + 一条 GPU 张量通路 + 一套 MDP 分解"。

1. **USD 作数据层**：场景以 USD 层级场景图描述，URDF / MJCF / 网格经转换器入库；`PhysxSchema` 携带 PhysX 专有参数。
2. **PhysX Direct-GPU + Tensor API**：运行时绕过 USD 读写，通过 prim 路径通配构造 `ArticulationView` 等视图，第一维为环境数 N，仿真状态与控制以 CUDA 张量批量读写。
3. **执行器夹在目标与物理之间**：每步把策略的关节目标经隐式（PhysX PD）或显式（Ideal PD / DC Motor / Delayed PD / Remotized PD / 神经网络）执行器算出力矩再交给求解器，详见 [隐式与显式执行器建模](../concepts/implicit-explicit-actuator-modeling.md)。
4. **平铺渲染与 Warp 射线**：多相机合并成一次渲染；几何感知另可用 Warp RayCaster。
5. **两种任务工作流**：Manager-Based（把 MDP 拆成观测 / 动作 / 奖励 / 终止 / 命令 / 课程 / 事件管理器，可配置替换）与 Direct（单类手写，开销最小）。论文测得 Direct 平均仅快约 3.5%（Anymal 粗糙地形，单卡）。

## 工程实践

- **选工作流**：新项目与消融多的研究用 Manager-Based；追求极致吞吐或移植 Isaac Gym 任务用 Direct（迁移见上文"从 Isaac Gym 迁移过来"）。
- **执行器要贴硬件**：有通信延迟用 Delayed PD、连杆传动用 Remotized PD、有实测数据用神经网络执行器（论文 §3.2；Spot 为例，见 [Spot sim2real](./nvidia-isaac-lab-spot-locomotion-sim2real.md)）。
- **感知选型**：低分辨率或单卡可用 RayCasterCamera，高分辨率或多卡大规模用 Tiled-Camera；USD-Camera 画质最高但并行约 48 个即显存溢出（论文 §4.2）。
- **域随机化的限制**：质量、摩擦、armature 等参数目前经 CPU API 修改，网格尺度与碰撞体类型只能在仿真开始前改（论文 §5.3），随机化项过重会拖慢吞吐（此处"拖慢"为推断，论文只指出走 CPU 路径）。
- **学习库**：内置 RSL-RL、RL-Games、SKRL、SB3、Ray，遵循 Gymnasium API；IL 走 RoboMimic（HDF5）并可转 LeRobot；少量演示可用 Isaac Lab Mimic / SkillGen 扩增。
- **多 GPU**：论文基准显示扩展近似线性，但单核 CPU 性能也会成为瓶颈（5090 工作站的例子）。

## 3.x 物理后端：版本与任务决定支持表

官方 main Physics Backends（2026-12-23 更新）：Isaac Sim PhysX 经 Kit 提供 TGS/PGS；Newton 基于 Warp，含 MJWarp/Kamino/VBD/MPM，无需 Isaac Sim；OvPhysX 以 USD 配置 PhysX，同样无需 Kit，且不应同进程混用。各任务 preset 的 physics 可选项并不相同，使用任务帮助信息确认；迁移策略还需验证关节/刚体顺序和轨迹结果。

实际 `scripts/tutorials/03_envs/run_cartpole_rl_env.py` 先 `parse_env_cfg` 读取任务与 Hydra overrides，再 `launch_simulation` 选择后端、`instantiate` 构建 env，循环随机 effort→env.step→obs/reward/terminated/truncated/info，每300步重置，最终 close。该示例不是训练算法，未执行。

```mermaid
flowchart LR
  A["任务与 Hydra 配置"] --> B["launch_simulation"]
  B --> C["任务指定 PhysX 或 Newton 或 OvPhysX"]
  C --> D["instantiate env"]
  D --> E["step / reset"]
  E --> F["观测 奖励 终止信号"]
  F --> E
```

历史兼容矩阵列 Sim 6.1 / Lab 3.0.0-EA、6.2 / 3.0.0-GA；新版 release 明确 3.1.0 对应 Sim 6.3（下文），不再以旧矩阵缺项为结论。

## Isaac Lab 3.1.0（2026-12-19）：从 Kit 到独立后端、编译 MDP 与神经动力学

[官方发布说明](https://github.com/isaac-sim/IsaacLab/releases/tag/v3.1.0) · [渲染器](https://isaac-sim.github.io/IsaacLab/v3.1.0/source/concepts/renderers.html) · [NeRD](https://isaac-sim.github.io/IsaacLab/v3.1.0/source/how-to/neural_robot_dynamics.html) · [固定代码](https://github.com/isaac-sim/IsaacLab/tree/v3.1.0)

| 新能力 | 工程价值和评测边界 |
|---|---|
| MDP2（实验） | Warp 融合执行/支持 CUDA graph 的完整步；G1 locomotion MDP 子计算 10×，完整步 1.3×；ANYmal-D 13×/1.3×；Cartpole 9×/3.3× |
| Newton Steel（实验） | 相对 MJWarp 训练吞吐 Franka 开抽屉 2.5×、ANYmal-D 平地 1.7×；非普适速度 |
| Newton OptiX | 64×64 RGB 渲染相比 Warp 7.3×（Franka cabinet）、7.9×（G1 terrain）、10×（Kuka–Allegro）；发布汇总最高 14×，不是端到端训练速度 |
| 多任务/学习 | reset 可更换网格、Franka pick/place 采样 2–8 件物体；原生 RSL-RL SAC、SuperMimic、视觉蒸馏、LEAPP |
| 传感器 | foveated（中心密外围稀）、standalone OVRTX lidar、实验 hydroelastic tactile；Kit-less XR Linux x86 单环境 |

**运行环境**：Sim 6.3、Python 3.12、PyTorch 2.11/CUDA 13.0、Warp 1.20.1、Newton 1.9.0；Newton Neural 0.1.0rc1（可选）。3.2 计划移除 Sim/Kit 执行、Kit/Rerun viewer 与遗留 RTX 选择器；新 RTX 用 OVRTX。升级时 actuator model limit 与 joint solver limit 分开，ONNX actuator 用 Warp-NN、TorchScript 用 Torch，不再自动 fallback；policy export 用 runner 方法。旧 Mimic 采数迁 AutoData。

### 渲染器与观测时间戳

| 渲染器 | 适用情况 |
|---|---|
| newton_warp | 轻量直接光照；无 motion vectors |
| newton_optix | 同 Warp 输出、RTX 硬件加速；刚体，不支持粒子/形变/Gaussian splats |
| ovrtx | 无 Kit 的 RTX Minimal 或 path tracing，含运动向量；异步模式可重叠计算 |
| isaacsim_rtx | 仅需遗留 Kit 工作流时 |

OptiX 文档顶部与详细节对 ARM64/DGX Spark 支持表述冲突，详细节称 OptiX 9.1 需 590 系以上驱动；实际平台兼容性需核查，不外推到任意 GPU。RTX 分区上限 15625；OVRTX 同配置共享 engine 可能缺 lidar 更新或错误运动向量，独立 log_file_path 可规避但增加显存。

异步 OVRTX 一次返回上一 capture、同时渲染当前帧，首帧/重置需等待新图；本体状态是当前的。深度反投影应使用 capture metadata 的 pose、intrinsics、frame；延迟一个采样，不必然是一个物理步。图像与本体时间戳对齐比仅看吞吐更重要。

### NeRD（Neural Robot Dynamics）

先采数值仿真中的探索轨迹，再拟合特定机器人的动力学，最后用该模型训练 RL policy。不同于通用视觉 world model，不预测视频。

- `newton_nerd`：网络替代机器人一步动力学，Newton 计算碰撞输入；保持 control period，sim.dt 等于该周期、decimation=1、num_substeps=1。Franka reach、ANYmal C flat。
- `newton_mjwarp_nerd`：学自由运动加速度，MJWarp 数值求解接触、物体及子步；Allegro 示例。两者均保留 Newton 的 scene/state 与 Lab 的观测/奖励/reset/render。
- 模型仅在录制的机器人、drive gains、步长与状态/控制/接触分布内有依据；mass/inertia/COM/armature 等契约不匹配须重采重训。独立模型不计算反力/加速度、外力无效，接触估计不等于标定力值，拒绝相关 IMU/PVA/wrench sensor。用数值 solver 验收 policy，不等于真实机器人验证。
- 先用 `uv sync --extra newton-neural` 配置环境，按官方 `scripts/neural/record.py` → `scripts/neural/train.py` → `isaaclab train ... physics=newton_nerd` → `isaaclab play --evaluate ... physics=newton_mjwarp`。完整示例及 checkpoint/clip 参数见官方文档；没有本地实际训练或 GPU 测速。

```mermaid
flowchart LR
    A["数值 solver 与探索动作"] --> B["按环境记录 state/control/contact"]
    B --> C["独立环境留出验证"]
    B --> D["训练 NeRD 动力学"]
    D --> C
    D --> E["Standalone NeRD 或 MJWarp 混合 solver"]
    E --> F["RL policy 训练"]
    F --> G["数值 MJWarp 闭环评估"]
```

## 源码运行时序图

以下为 v3.1.0 静态代码的 NeRD 入口，而非传统 MDP 的通用假设。

```mermaid
sequenceDiagram
    autonumber
    participant R as scripts/neural/record.py
    participant E as ManagerBasedRLEnv
    participant C as NeRDDynamicsRecorder
    participant W as TrajectoryWriter
    participant D as Recorded dataset
    participant T as scripts/neural/train.py
    participant S as NeRD solver adapter
    R->>E: resolve_task_config, launch, reset
    loop num_frames
        R->>E: env.step
        E->>C: record_pre_step state and contact
        E->>C: record_post_step consumed controls and validity
        C->>W: flush shard every shard_frames
        W->>D: write native shard
    end
    R->>C: close and dump env YAML
    T->>D: read recorded dataset and split windows
    T->>T: fit normalization, LossOneStep optimize
    T->>T: save checkpoint then held-out report
    S->>S: load_nerd, bind articulation, check_model
    E->>S: step on declared control or physics timestep
    S-->>E: updated state
```

代码获取范围与各 blob、运行接口限制见[版本归档](../../sources/sites/isaac-lab-v310-release-renderers-nerd.md)。关注 [Sim2Real 纵深](../../roadmap/depth-sim2real.md) 的数值动力学验收；不把训练速度当作 sim2real 或硬件安全保证。

## 局限

> 以下主要依据 2025 论文，须与上文 3.1.0 的新能力和适用范围分开阅读。

- **参数写入走 CPU**：仿真参数（质量、摩擦、关节属性）与视觉随机化当前不在 GPU 路径上（论文 §2.2、§5.3）。
- **管理器开销**：Manager-Based 有 CPU 编排与 kernel 启动开销，作者以 CUDA Graph 为后续方向，尚未交付。
- **渲染成本**：感知任务吞吐明显低于状态任务；LiDAR / 雷达与平铺渲染的整合尚未完成；平铺渲染画质略低于 USD-Camera。
- **接触与形变的近似**：视触觉传感器用顺从接触模型，不显式建模形变；DC Motor 执行器不模拟电气动力学。
- **Newton 后端仍是实验分支**：只覆盖部分环境，功能对等是"未来几个月"的目标（论文 §7.1.5）；Isaac Lab-Arena 在论文发表时尚未开源。
- **证据口径**：论文是厂商技术报告，§6 的应用成果多为转述第三方工作，且没有与其他 GPU 仿真器的横向速度对比；该点为本页对论文的归纳。

## 推荐继续阅读

- Isaac Lab 文档首页：<https://isaac-sim.github.io/IsaacLab/v2.1.0/>
- Isaac Lab 迁移指南：<https://isaac-sim.github.io/IsaacLab/v1.0.0/source/migration/index.html>

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2511.04831)

## 公司路线日期口径

2024-06-26 首个正式版本 v1.0.0；不使用继承的 Orbit 提交或 2025 年论文日期。 [日期证据](https://github.com/isaac-sim/IsaacLab/releases/tag/v1.0.0)。详见[本轮日期核查](../../sources/sites/company-roadmap-date-audit-2026-10-08.md)；版本事件与原始产品首发分别记录。

## 参考来源

- [Isaac Lab 3.1.0 发布说明、渲染与 NeRD 原文核查](../../sources/sites/isaac-lab-v310-release-renderers-nerd.md)

- [2026-12-25 Sim/Lab 官方兼容矩阵及后端](../../sources/sites/isaac-sim-lab-official-docs-20261225.md)

- [公司路线日期核查](../../sources/sites/company-roadmap-date-audit-2026-10-08.md)

- **ingest 档案：** [sources/repos/isaac_lab.md](../../sources/repos/isaac_lab.md)
- **Agent Skills 官方资料：** [sources/sites/isaac-lab-agent-skills.md](../../sources/sites/isaac-lab-agent-skills.md)
- **ingest 档案：** [sources/repos/isaac_sim.md](../../sources/repos/isaac_sim.md)
- 官方文档：<https://isaac-sim.github.io/IsaacLab/v2.1.0/>
- Task Design Workflows：<https://isaac-sim.github.io/IsaacLab/main/source/overview/core-concepts/task_workflows.html>
- Ao et al., *Bounded Ratio Reinforcement Learning* (2026) — 在 Isaac Lab 中验证新算法
- **ingest 档案：** [sources/papers/policy_optimization.md](../../sources/papers/policy_optimization.md) — PPO/BRRL 与 Isaac Lab 的结合应用
- **ingest 档案：** [P³ 论文摘录（arXiv:2607.25541）](../../sources/papers/p3_arxiv_2607_25541.md) — Lab + 定制 rsl_rl 的 VAE-PPO 矩匹配训练
- **ingest 档案：** [sources/courses/nvidia_getting_started_isaac_lab.md](../../sources/courses/nvidia_getting_started_isaac_lab.md) — 官方四模块入门：Cartpole / UR10 reach / 三类 sim-to-real 桥接
- **ingest 档案：** [sources/courses/nvidia_sim_to_real_so101_isaac.md](../../sources/courses/nvidia_sim_to_real_so101_isaac.md) — SO-101 课：仿真 DR 遥操作采数、策略评测与 sim2real 对照实验
- **ingest 档案：** [sources/courses/isaac_lab_implicit_explicit_actuators.md](../../sources/courses/isaac_lab_implicit_explicit_actuators.md) — Implicit / Explicit 执行器官方文档索引
- **ingest 档案：** [具身智能研究室训练栈分层解读](../../sources/blogs/wechat_embodied_ai_lab_robot_training_stack_layers_2026.md) — OpenUSD / PhysX / Lab Views 统一场景–物理–学习接口的策展归纳
- **ingest 档案：** [RL vs GC 论文摘录（arXiv:2506.17832）](../../sources/papers/leveling_playing_field_rl_vs_gc_arxiv_2506_17832.md) — DirectRLEnv 四旋翼跟踪 + Optuna 几何控制

- [`sources/papers/sun_awesome_wm_2511_04831_isaac-lab-a-gpu-accelerated-simulation-f.md`](../../sources/papers/sun_awesome_wm_2511_04831_isaac-lab-a-gpu-accelerated-simulation-f.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2511.04831>

- [isaac_lab_environments](../../sources/repos/isaac_lab_environments.md)

- [simulation_tools](../../sources/papers/simulation_tools.md)

- [nvidia_isaac_lab_spot_locomotion_sim2real](../../sources/blogs/nvidia_isaac_lab_spot_locomotion_sim2real.md)

- [nvidia_isaac_lab_ur10e_industrial_assembly_sim2real](../../sources/blogs/nvidia_isaac_lab_ur10e_industrial_assembly_sim2real.md)

- [agile_arxiv_2603_20147](../../sources/papers/agile_arxiv_2603_20147.md)

- [wbc_agile](../../sources/repos/wbc_agile.md)

- [rl-vs-gc](../../sources/repos/rl-vs-gc.md)

- [isaaclab_arena](../../sources/repos/isaaclab_arena.md)

- [nvidia_isaac_lab_arena_generalist_policy_eval](../../sources/blogs/nvidia_isaac_lab_arena_generalist_policy_eval.md)

## 关联页面

- [FlashNeRD](./paper-flashnerd.md) — 有界流式神经动力学与 65536 环境 PPO 吞吐，区分独立/混合求解。

- [DexBench](./dexbench.md) — RLWRLD × NVIDIA 工业灵巧规格；Arena README 仍标 coming soon，勿当成已注册环境
- [Getting Started With Isaac Lab](./nvidia-getting-started-isaac-lab.md) — 官方入门课：manager 任务设计与 sim-to-real 分类
- [Spot locomotion Sim2Real（官方博客）](./nvidia-isaac-lab-spot-locomotion-sim2real.md) — Researcher Kit + `Isaac-Velocity-Flat-Spot-v0` + Orin 部署
- [UR10e 工业装配 Sim2Real（官方博客）](./nvidia-isaac-lab-ur10e-industrial-assembly-sim2real.md) — IndustReal + Isaac ROS + UR 力矩阻抗
- [Isaac Lab 默认环境](./isaac-lab-default-environments.md) — v3.0.0 全部 197 个注册任务的分族清单与命名法
- [Isaac Sim](./isaac-sim.md) — 仿真底座（USD / PhysX / 传感器）
- [NVIDIA Physical AI 工具链技术地图](../overview/nvidia-physical-ai-toolchain-technology-map.md) — Isaac Lab 在端到端七段工作流中的位置
- [Isaac Gym / Isaac Sim / Isaac Lab 总览](./isaac-gym-isaac-lab.md) — 三代产品定位与迁移路径
- [Isaac Teleop](./isaac-teleop.md) — Lab 3.x XR 主线（取代 `openxr` 设备栈）；Televiz + LeRobot + 无标记手重建
- [Isaac Gym](./isaac-gym.md) — 旧一代独立 GPU RL 前身
- [RSL-RL](./rsl-rl.md) — 默认 PPO / 蒸馏后端；可选 BF16 `update()`
- [Robotic World Model（ETH RSL，RWM / RWM-U）](./robotic-world-model-eth-rsl.md) — Isaac Lab 扩展的神经动力学与想象训练参考实现
- [Newton Physics](./newton-physics.md) — Isaac Lab 存在 `feature/newton` 与 `newton_kamino` 等物理后端
- [MuJoCo Warp](./mujoco-warp.md) — `newton_mjwarp` preset 的刚体后端
- [NVIDIA Warp](./nvidia-warp.md) — Newton / MJWarp 的 JIT 计算层
- [NVIDIA Cosmos](./nvidia-cosmos.md) — 学习式世界模型；与 Lab/Newton 解析仿真互补
- [训练栈分层地图](../overview/robot-training-stack-layers-technology-map.md) — 大平台层定位；与 Playground/mjlab 非同一竞争平面
- [MuJoCo Playground](./mujoco-playground.md) — 轻量 time-to-robot 入口，复杂任务可再迁移至 Lab
- [mjlab](./mjlab.md) — 借用 Lab manager-based API 的 MuJoCo Warp 折中栈
- [isaac_asimov（Asimov 1）](./isaac-asimov.md) — Menlo 官方 Isaac Lab locomotion 扩展（PPO + AMP）
- [REFINE-DP（论文实体）](./paper-loco-manip-161-157-refine-dp.md) — Isaac Lab 上 DP 规划器与 RL loco-manip 联合微调（arXiv:2603.13707）
- [AGILE（论文实体）](./paper-agile-humanoid-loco-manipulation.md) — Lab 之上的人形 RL 全生命周期工作流（Prepare→Deploy；arXiv:2603.20147，WBC-AGILE）
- [HTD 解耦 WBC](paper-humanoid-touch-dream.md) — HTD 开源下肢+腰控制器（Lab 2.2.0，单 GPU，G1 零样本）
- [RL vs GC](./paper-rl-vs-gc.md) — Lab DirectRLEnv 上对称比较 PPO 与几何控制（RSS 2025）
- [P³](./paper-p3.md) — Lab + 定制 rsl_rl：VAE-PPO 矩匹配主训与 LSFT（G1 感知地形）
- [legged_gym](./legged-gym.md) — 旧一代足式 RL 训练栈，工程经验可迁移
- [Reinforcement Learning](../methods/reinforcement-learning.md)
- [Cartpole 问题](../concepts/cartpole.md) — Lab 教学任务 `Isaac-Cartpole-v0` 与 Gym CartPole 对照
- [Locomotion](../tasks/locomotion.md)
- [Implicit / Explicit 执行器建模](../concepts/implicit-explicit-actuator-modeling.md)
- [Sim2Real](../concepts/sim2real.md)
- [StackForce](./stackforce.md) — CAD/URDF→SimReady Isaac 工程导出与训练向导
- [Isaac-RL-Two-wheel-Legged-Bot](./isaac-rl-two-wheel-legged-bot.md) — Flamingo 双轮足 Lab 扩展（Sim 4.5 / Lab 2.0 + CaT）
- [Isaac Lab-Arena](./isaac-lab-arena.md) — Lab 扩展：乐高式任务策展、GPU 并行评测、EnvHub 与社区 benchmark 统一核
- [LW BENCHHUB TOUR](./lw-benchhub-tour.md) — Arena EnvHub + 光轮厨房 + SmolVLA 双臂闭环与数据飞轮

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

- [paper-chord-contact-wrench-dexterous-manipulation](../entities/paper-chord-contact-wrench-dexterous-manipulation.md)
- [paper-humanoid-touch-dream](./paper-humanoid-touch-dream.md)
- [rl-vs-geometric-control](../comparisons/rl-vs-geometric-control.md)
- [autodl](./autodl.md)
- [matpool](./matpool.md)
- [featurize](./featurize.md)
- [gpushare](./gpushare.md)
- [ai-galaxy](./ai-galaxy.md)
- [model-based-rl](../methods/model-based-rl.md)

## 一句话记忆

> Isaac Lab 是 NVIDIA 当前官方主推、建立在 Isaac Sim 之上的 robot learning 框架，是 Isaac Gym 这条线的现代后继者：做新项目优先选它。
