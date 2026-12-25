---
type: entity
tags: [entity, simulator, isaac, isaac-sim, omniverse, gpu-simulation, usd, sensors, nvidia, sim2real]
status: complete
updated: 2026-12-25
related:
  - ./isaac-lab.md
  - ./isaac-gym.md
  - ./isaac-gym-isaac-lab.md
  - ./nvidia-omniverse.md
  - ./nvidia-learn-openusd.md
  - ../comparisons/mujoco-vs-isaac-sim.md
  - ../comparisons/mujoco-vs-isaac-lab.md
  - ./newton-physics.md
  - ./isaac-teleop.md
  - ./lumina-embodied.md
  - ../concepts/sim2real.md
  - ../methods/reinforcement-learning.md
  - ../queries/simulator-selection-guide.md
  - ../concepts/software-in-the-loop.md
  - ./omnigraph.md
  - ./paper-humanoidvln.md
  - ./fiveages-sim-robot-descriptions.md
  - ../comparisons/robot-description-catalogs.md
sources:
  - ../../sources/sites/isaac-sim-lab-official-docs-20261225.md
  - ../../sources/repos/isaac_sim.md
  - ../../sources/repos/isaac_gym_isaac_lab.md
  - ../../sources/papers/simulation_tools.md
  - ../../sources/sites/lumina-embodied-ai.md
  - ../../sources/papers/humanoidvln_arxiv_2608_12860.md
  - ../../sources/repos/fiveages-sim-robot-descriptions.md
  - ../../sources/courses/nvidia_learn_openusd.md
  - ../../sources/sites/nvidia-isaac-sim-sil-tutorial.md
  - ../../sources/sites/nvidia-isaac-sim-omnigraph.md
  - ../../sources/sites/nvidia-omniverse-omnigraph.md
  - ../../sources/repos/isaac_sim_ws.md
  - ../../sources/sites/nvidia-isaac-sim-agent-skills.md
original:
  - ../../sources/sites/isaac-sim-lab-official-docs-20261225.md
  - ../../sources/repos/isaac_sim_reading_docs_readme_is01.md
summary: "NVIDIA Isaac Sim 是基于 Omniverse / OpenUSD 的机器人仿真应用：资产导入、PhysX/Newton 物理、RTX 传感器、合成数据与 ROS 2 SIL；是 Isaac Lab 的仿真底座，与已弃用的 Isaac Gym 不是同一代产品。"
---

# Isaac Sim

**Isaac Sim** 是 NVIDIA 基于 **Omniverse / OpenUSD** 的机器人仿真应用：导入 URDF/MJCF/CAD/USD，用 PhysX（及 Newton）做物理，用 RTX 与物理传感器做感知仿真，并连接合成数据、ROS 2 SIL 与 [Isaac Lab](./isaac-lab.md) 训练栈。

## 一句话定义

> Isaac Sim 是机器人仿真**工作台与底座**（场景、物理、传感器、外部栈连接），不是 RL 算法库；当前官方学习主线 [Isaac Lab](./isaac-lab.md) 跑在它之上，而 [Isaac Gym](./isaac-gym.md) 是更早的独立 GPU RL 仿真产品线。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| USD / OpenUSD | Universal Scene Description | Omniverse 共享场景与资产描述格式 |
| PhysX | NVIDIA PhysX | Isaac Sim 默认刚体/接触物理后端 |
| RTX | NVIDIA RTX | 光追渲染与视觉传感器仿真路径 |
| SIL | Software-in-the-Loop | 在仿真中接外部机器人栈（如 ROS 2）做软硬件联调前验证；见 [概念页](../concepts/software-in-the-loop.md)（勿与 Spatial Intelligence Lab 混淆） |
| SDG | Synthetic Data Generation | Replicator 等合成标注数据管线 |
| Kit | Omniverse Kit | Isaac Sim 所依赖的应用运行时框架 |
| RL | Reinforcement Learning | 策略学习；训练通常上移到 Isaac Lab |
| URDF | Unified Robot Description Format | 机器人模型导入常用描述 |
| ROS 2 | Robot Operating System 2 | 真机/中间件栈与仿真桥接 |

## 先说结论

- **新实验的仿真底座**：需要高保真渲染、传感器、USD 资产或 ROS 2 SIL 时，优先 Isaac Sim。
- **训练框架另页**：大规模 PPO / IL 环境编排看 [Isaac Lab](./isaac-lab.md)，不要把 Sim 当成「Gym 的下一版本号」。
- **与 Gym 的关系**：Gym 是独立 legacy GPU RL 产品；Sim + Lab 是 Omniverse 主线。总览见 [Isaac Gym / Isaac Sim / Isaac Lab](./isaac-gym-isaac-lab.md)。

## 为什么重要

- 把 **资产、物理、传感、外部栈** 放在同一 OpenUSD stage 上，避免「训练用一套、感知验证又一套」的断裂。
- 官方生态把它放在 **场景搭建 / SIL / SDG** 位置，把 **RL/IL 训练** 明确交给 Isaac Lab（见官方 Robotics Ecosystem 分工）。
- 对视觉域随机化、光追合成数据、LiDAR/深度噪声等，比纯状态型 Gym 时代栈更完整。

## 它解决什么问题

| 工作流 | Isaac Sim 的角色 |
|--------|------------------|
| 资产导入与场景配置 | URDF / MJCF / CAD / USD → 共享 stage |
| 物理与传感器仿真 | PhysX / Newton + RTX / 物理传感器 |
| 合成数据 | Replicator 标注与随机化写出 |
| Software-in-the-loop | ROS 2 / 外部控制栈预硬件验证；[Software-in-the-Loop](../concepts/software-in-the-loop.md) + [OmniGraph](./omnigraph.md) |
| 为学习准备场景 | 给 Isaac Lab 准备可训练机器人与环境 |

## 核心类图

对齐官方 Python API（`isaacsim.simulation_app` / `isaacsim.core.api`）。standalone 脚本必须先构造 `SimulationApp`，再导入依赖 Kit 扩展的模块：

```mermaid
classDiagram
    class SimulationApp {
        +launch_config dict
        +update()
        +close()
        +app IApp
        +context UsdContext
    }
    class AppFramework {
        +framework
        +app IApp
    }
    class SimulationContext {
        +reset()
        +step(render)
        +play() / pause()
        +get_physics_dt()
    }
    class World {
        +scene Scene
        +reset()
        +step()
    }
    class Scene {
        +add(prim)
        +robots / objects
    }
    class Articulation {
        +initialize()
        +get_joint_positions()
        +apply_action()
    }
    class ArticulationController {
        +apply_action(actions)
    }
    SimulationContext <|-- World
    World *-- Scene
    Scene o-- Articulation
    Articulation --> ArticulationController : uses
    note for SimulationApp "必须先于其它 Isaac 模块实例化"
```

## 源码运行时序图

以 standalone Python 脚本 + Core API 主循环为准（扩展模式勿再建 `SimulationApp` / 新 `World`，应复用已有 Kit timeline）。仓库入口：[isaac-sim/IsaacSim](https://github.com/isaac-sim/IsaacSim)，文档：[Isaac Sim Docs](https://docs.isaacsim.omniverse.nvidia.com/latest/index.html)。

```mermaid
sequenceDiagram
    autonumber
    actor Dev as 开发者 / 脚本
    participant App as SimulationApp<br/>Kit 启动
    participant W as World / SimulationContext
    participant Sc as Scene + Articulation
    participant Phys as PhysX / Newton
    participant RTX as RTX 渲染 / 传感器
    participant Out as Lab / Replicator / ROS 2

    Dev->>App: SimulationApp(launch_config)
    App-->>Dev: Kit 就绪（此后才可 import core）
    Dev->>W: World(...) / SimulationContext(...)
    Dev->>Sc: 加载 USD / URDF，添加机器人与物体
    Dev->>W: reset()
    loop 仿真步进
        Dev->>Sc: 写关节动作 / 控制图
        Dev->>W: step(render=True/False)
        W->>Phys: 物理子步
        W->>RTX: 可选渲染与传感器 readout
        Phys-->>Sc: 状态 / 接触
        RTX-->>Out: RGB·深度·LiDAR / 标注帧
    end
    Dev->>Out: 导出数据集或接 Isaac Lab / ROS 2
    Dev->>App: close()
```

- **关键路径：** 本地或容器按官方 Quick Install → `SimulationApp` → `World` 步进；训练并行环境再上移到 [Isaac Lab](./isaac-lab.md) 的 `ManagerBasedRLEnv` / `DirectRLEnv`。
- **开源状态（截至 2026-07-21）：** 官方仓 [isaac-sim/IsaacSim](https://github.com/isaac-sim/IsaacSim) 以 Apache 2.0 开源仿真栈；具体安装通道仍以文档 Workstation / Container / Python Environment 为准。

## 架构与生态位置

```mermaid
flowchart TB
  subgraph base["底座"]
    OV[Omniverse Kit / OpenUSD]
    PHYS[PhysX / Newton]
    RENDER[RTX + 物理传感器]
  end
  subgraph sim["Isaac Sim"]
    IMP[资产导入与场景]
    CFG[传感器 / 语义 / 通信图]
    RUN[仿真步进]
  end
  subgraph down["下游"]
    LAB[Isaac Lab 训练]
    SDG[Replicator SDG]
    ROS[ROS 2 SIL]
  end
  OV --> sim
  PHYS --> RUN
  RENDER --> RUN
  IMP --> CFG --> RUN
  RUN --> LAB
  RUN --> SDG
  RUN --> ROS
```

## 什么时候优先用 Isaac Sim

- 需要 **光追级视觉**、LiDAR / 深度噪声、合成数据
- 需要 **ROS 2 / 整机栈 SIL**
- 已确定用 **Isaac Lab** 训练，要在同一 USD 生态里准备资产

若不需要 Omniverse 渲染与传感器、只想轻量 GPU RL，可对照 [mjlab](./mjlab.md) / [MuJoCo](./mujoco.md) 选型（见 [仿真器选型指南](../queries/simulator-selection-guide.md)）。

## Agent Skills：面向 AI Agent 的仿真工作流

Isaac Sim 将一组可复用工作流指南随产品发布，让 AI 编码 Agent 能按需读取操作步骤，而不是从零猜测 API 用法。

- 每项技能以 `SKILL.md` 描述适用任务、步骤、代码片段与常见陷阱；可附 `scripts/` 和 `references/`。
- 技能覆盖 Isaac Sim 本身的构建、调试、性能分析，也覆盖下游用户的仿真工作，例如机器人导入、物理配置、导航、操作、传感器、合成数据、渲染与 ROS 2。
- 官方文档称技能随源码、pip 包和二进制包提供；安装后可从 `skills/` 目录接入 Agent。索引见 [官方技能清单](../../sources/sites/nvidia-isaac-sim-agent-skills.md)。
- 运行远程控制类技能时需注意权限边界：官方文档指出它们可能在 Kit 进程中执行任意 Python，并建议将 Python Server 绑定到 `127.0.0.1`。

## 核心原理：导入 → 配置 → 仿真 → 连接外部栈

官方 Workflow Overview 把使用过程拆成四步，且每一步都作用于**同一个共享场景**（OpenUSD stage）：

1. **导入**：场景、机器人、传感器、目标物体等资产（URDF / MJCF / CAD / USD / NuRec）。
2. **配置**：机器人物理、传感器、通信图（OmniGraph）与语义标注。
3. **仿真**：PhysX 或 Newton 做物理，RTX 与物理传感器做感知输出。
4. **连接**：合成数据（Replicator）、ROS 2 SIL、Isaac Lab 训练。

两条典型路径：SDG 是「标注场景 → 变化条件 → 仿真 → 渲染传感器输出」；SIL 是「配置物理、传感器与通信图 → 在上硬件前验证外部栈」。

## 工程实践

- **安装通道**：Quick Install、Workstation、Container、Python（pip / conda）；CI 与远程流程优先容器或 pip。
- **源码构建**：仓库 `./build.sh`（需 GCC/G++ 11、Git LFS），产物运行 `isaac-sim.sh`；首次启动需加载并缓存扩展与 shader，可达数分钟，之后约 10–30 秒。
- **硬件**：官方给出的本地最低 GPU 为 RTX 4080，数据中心最低 A40（以官方 GPU 要求页为准）。
- **学习路径**：UI 基础 → Python 脚本 → URDF 导入 → ROS 2 TurtleBot → Replicator SDG → 为 Isaac Lab 准备机器人。

## 6.x 兼容性核查

2026-12-18 官方 Cross-product compatibility 页面列出的配对：Sim 6.1.0 ↔ Isaac Lab v3.0.0-EA / Newton 1.5.0；6.2.0 ↔ v3.0.0-GA / Newton1.6.1；6.3.0 ↔ Newton1.9.0，未列已验证 ROS workspace 与 Isaac Lab 配对。对应 ROS workspace 应选匹配 release，不以 main 分支替代；Isaac ROS 另按其兼容表。配对不能保证跨物理后端策略一致，也不能据此宣称已进行软件安装或真机验证。

## 局限

- 不是 RL 算法库：并行训练、任务管理应交给 [Isaac Lab](./isaac-lab.md)。
- 依赖 RTX 级 GPU 与较大的软件栈，首次启动慢；Linux 源码构建对编译器版本有限制。
- 推断：高保真渲染与传感器会带来比轻量状态型仿真更高的资源开销，只做轻量 GPU RL 时未必划算（见上文选型对照）。

## 常见误区

### 1. 以为 Isaac Sim = Isaac Lab

不对。Sim 是仿真应用/底座；Lab 是其上的 learning 框架。

### 2. 以为 Isaac Sim = Isaac Gym 改名

不对。Gym 是早期独立 GPU RL 仿真；Sim 走 Omniverse，承接的是完整机器人仿真工作台。

### 3. 在扩展里再 new 一个 SimulationApp / World

扩展模式下 Kit 已在跑；应使用已有 `SimulationContext` / timeline，否则易破坏物理视图。

## 推荐继续阅读

- [机器人论文阅读笔记：HumanoidVLN](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/08_Navigation/HumanoidVLN__Physics-Grounded_Simulator_and_Benchmark_for_Vision-Language_Navigation/HumanoidVLN__Physics-Grounded_Simulator_and_Benchmark_for_Vision-Language_Navigation.html)
- Isaac Sim 文档首页：<https://docs.isaacsim.omniverse.nvidia.com/latest/index.html>
- 开源仓库：<https://github.com/isaac-sim/IsaacSim>
- Core API：<https://docs.isaacsim.omniverse.nvidia.com/latest/py/source/extensions/isaacsim.core.api/docs/index.html>
- 中文社区入门（Lumina）：[Isaac Sim 一百讲（1）安装](https://lumina-embodied.ai/blog/isaac101-1)

## 参考来源

- [2026-12-25 Sim/Lab 官方兼容矩阵](../../sources/sites/isaac-sim-lab-official-docs-20261225.md)

- [isaac_sim_ws 源码归档](../../sources/repos/isaac_sim_ws.md)（<https://github.com/flexivrobotics/isaac_sim_ws>）
- **Agent Skills 官方文档归档：** [nvidia-isaac-sim-agent-skills.md](../../sources/sites/nvidia-isaac-sim-agent-skills.md)

- **ingest 档案：** [sources/repos/isaac_sim.md](../../sources/repos/isaac_sim.md)
- **ingest 档案：** [sources/repos/isaac_gym_isaac_lab.md](../../sources/repos/isaac_gym_isaac_lab.md)
- 官方文档：What Is Isaac Sim / Workflow Overview / Robotics Ecosystem
- **ingest 档案：** [sources/papers/simulation_tools.md](../../sources/papers/simulation_tools.md)
- **社区教程入口：** [Lumina 官网归档](../../sources/sites/lumina-embodied-ai.md)（Isaac Sim 一百讲 1–5）
- **ingest 档案：** [fiveages-sim/robot_descriptions](../../sources/repos/fiveages-sim-robot-descriptions.md) — URDF → `robot_usds` USD

## 关联页面

- [Reinforcement Learning (RL, 强化学习)](../methods/reinforcement-learning.md) — Isaac Lab 消费仿真物理与传感器输出，环境配置和策略训练职责应分开核对。
- [Auto-labeling Pipelines (自动化标注流水线)](../methods/auto-labeling-pipelines.md) — Replicator 合成数据需对应场景语义和传感器配置，标注正确性不能只靠渲染观感判断。

- [Isaac Lab](./isaac-lab.md) — 跑在 Sim 上的官方 robot learning 框架
- [Isaac Gym](./isaac-gym.md) — 旧一代独立 GPU RL 仿真（legacy）
- [Isaac Gym / Isaac Sim / Isaac Lab 总览](./isaac-gym-isaac-lab.md) — 三代产品关系与迁移
- [NVIDIA Omniverse](./nvidia-omniverse.md) — Kit / USD / RTX 底座
- [NVIDIA Learn OpenUSD](./nvidia-learn-openusd.md) — USD stage/composition 官方课纲
- [MuJoCo vs Isaac Sim](../comparisons/mujoco-vs-isaac-sim.md)
- [Newton Physics](./newton-physics.md) — 可选物理后端方向
- [Isaac Teleop](./isaac-teleop.md) — XR 遥操作与示范采集（Televiz 与 CloudXR 共用一条连接）
- [Lumina 具身智能社区](./lumina-embodied.md) — 中文 Isaac Sim 一百讲与社区 Talks
- [Sim2Real](../concepts/sim2real.md)
- [仿真器选型指南](../queries/simulator-selection-guide.md)
- [HumanoidVLN](./paper-humanoidvln.md) — 在 Sim 上做人形物理 VLN 评测（四本体 + FR；待开源）
- [fiveages-sim robot_descriptions](./fiveages-sim-robot-descriptions.md) — 国内机型 URDF → 姊妹仓 `robot_usds` USD
- [机器人描述目录选型](../comparisons/robot-description-catalogs.md)
- [OmniGraph](./omnigraph.md) — 可视化脚本：ROS 2、传感器、控制器与 Replicator 编排
- [NVIDIA Omniverse NuRec](./nvidia-nurec.md) — USDZ 神经体积 + `OmniNuRecVolumeAPI`
- [Instant NuRec](./paper-instant-nurec.md) — 驾驶日志前向重建（AV 路径；机器人单目/双目走 3DGRUT）
- [Adams vs MuJoCo vs Isaac Sim：三类物理问题选型](../comparisons/adams-vs-mujoco-vs-isaac-sim-three-problem-types.md) — 与 Adams / MuJoCo 的分工：三类物理问题选型（含 Isaac Sim 许可与 6.x 版本核对）

## 一句话记忆

> Isaac Sim 是 Omniverse 上的机器人仿真底座；Lab 在它上面做学习，Gym 是更早的另一条 GPU RL 产品线。
