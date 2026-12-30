---
type: entity
tags: [software, simulation, physics-engine, gpu, warp, mujoco-warp, openusd, differentiable, linux-foundation, nvidia]
status: complete
updated: 2026-11-14
related:
  - ./paper-flashnerd.md
  - ./tactilesim-newton.md
  - ./paper-dat-divide-and-truncate.md
  - ./paper-mixed-mpm-stiff-elastoplasticity.md
  - ./particles4all.md
  - ./lightwheel-robofinals.md
  - ./paper-kamino.md
  - ./mujoco.md
  - ./mujoco-playground.md
  - ../overview/robot-training-stack-layers-technology-map.md
  - ./mjlab.md
  - ./mujoco-mjx.md
  - ./isaac-gym-isaac-lab.md
  - ./nvidia-omniverse.md
  - ./nvidia-cosmos.md
  - ./nvidia-warp.md
  - ./mujoco-warp.md
  - ../comparisons/mujoco-vs-isaac-sim.md
  - ../queries/simulator-selection-guide.md
  - ../methods/reinforcement-learning.md
  - ../concepts/sim2real.md
  - ./omnisim.md
  - ./nvidia-gtc.md
  - ./robosimstudio.md
  - ./steel-newton-solver.md
original:
  - ../../sources/sites/newton-physics-docs-overview_reading_np1.md
sources:
  - ../../sources/repos/newton-physics.md
  - ../../sources/sites/newton-solvers-catalog.md
  - ../../sources/repos/newton-kamino-solver.md
  - ../../sources/sites/disney-kamino.md
  - ../../sources/papers/dat_arxiv_2604_15513.md
  - ../../sources/papers/mixed_mpm_siggraph_2026.md
  - ../../sources/sites/nvidia-mixed-mpm.md
  - ../../sources/papers/kamino_arxiv_2603_16536.md
  - ../../sources/sites/nvidia-newton-physics.md
  - ../../sources/sites/newton-physics-docs-overview.md
  - ../../sources/repos/nvidia-warp.md
  - ../../sources/repos/mujoco-warp.md
  - ../../sources/blogs/wechat_embodied_ai_lab_robot_training_stack_layers_2026.md
  - ../../sources/sites/lightwheel_robofinals_newton_native_benchmark.md
  - ../../sources/repos/omnisim.md
  - ../../sources/sites/steel-skild-ai.md
  - ../../sources/repos/steel-newton.md
summary: "Newton 是 Linux Foundation 托管的 GPU 加速、可扩展、可微物理引擎：基于 NVIDIA Warp，以 MuJoCo Warp 为主要后端，支持 URDF/MJCF/USD 与 XPBD/VBD/MuJoCo/Featherstone/SemiImplicit/Kamino/ImplicitMPM/Style3D；Lightwheel RoboFinals 发布首个 Newton-native 全栈评测 benchmark（22 任务）。"
---

# Newton Physics（物理引擎）

**Newton** 是面向机器人学与仿真研究的 **GPU 加速、可扩展、可微** 物理引擎：在 [NVIDIA Warp](./nvidia-warp.md) 上实现核心计算，集成 [MuJoCo Warp](./mujoco-warp.md) 作为**主要刚体后端**，并强调 [OpenUSD](https://openusd.org/) 场景组合与现代 Python API。项目由 **Disney Research、Google DeepMind、NVIDIA** 发起，现由 **Linux Foundation** 社区维护（代码 Apache-2.0）。

## 一句话定义

Newton 是 Linux Foundation 托管、基于 NVIDIA Warp 与 MuJoCo Warp 的 GPU 加速、可扩展、可微的开源机器人物理引擎，用统一的 `Model` / `State` / `Solver` 抽象承载多种求解器后端。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| GPU | Graphics Processing Unit | 大规模并行仿真训练的算力基础 |
| MuJoCo | Multi-Joint dynamics with Contact | 接触丰富的刚体物理；Newton 经 MuJoCo Warp 承接 |
| XPBD | Extended Position-Based Dynamics | 位置基约束求解器之一 |
| VBD | Vertex Block Descent | 布料 / 可变形求解器 |
| MPM | Material Point Method | ImplicitMPM 后端：颗粒、雪、流体等连续介质 |
| USD | Universal Scene Description | OpenUSD 场景组合与资产交换 |
| URDF | Unified Robot Description Format | 统一机器人描述格式 |
| MJCF | MuJoCo XML Format | MuJoCo 的模型与场景描述格式 |
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略 |
| WFM | World Foundation Model | [NVIDIA Cosmos](./nvidia-cosmos.md) 的学习式世界模型；与本引擎解析物理互补 |

## 为什么重要？

- **机器人学习的主干正在 GPU 化**：大规模并行 rollout、可微仿真与系统辨识越来越依赖「Python 友好 + GPU 吞吐 + 可插拔求解器」的引擎，而不仅是单机 CPU 步进。
- **MuJoCo 生态的 GPU 延伸**：Newton 把 **MuJoCo Warp** 纳入统一框架，同时保留 XPBD / VBD / Featherstone / [Kamino](./paper-kamino.md) / ImplicitMPM / Style3D 等后端，便于在同一套 `Model` / `State` / `Solver` 抽象下做对比与扩展。
- **与 NVIDIA 机器人栈对齐**：官方叙事与 **Isaac Sim / Isaac Lab**、**MuJoCo Playground** 兼容；Isaac Lab 侧已有 `feature/newton` 与 `newton_kamino` 等 preset。厂商 FAQ 把本引擎（及 Omniverse）放在 **解析仿真** 一侧，把 [Cosmos](./nvidia-cosmos.md) Transfer 放在「仿真视频 → 照片级合成数据」一侧。
- **评测栈落地**：[Lightwheel RoboFinals](./lightwheel-robofinals.md) 宣称 **首个 fully Newton-native benchmark**——资产/求解器/遥操作/数据/评测全栈在 Newton 重建（首发 22 家庭/医院/工厂任务）；光轮在 Newton **TSC** 参与资产标准与可变形求解器。

## 核心能力

| 维度 | 要点 |
|------|------|
| **计算** | Warp 驱动 GPU 仿真；目标是把日级仿真压到分钟级（厂商页叙事） |
| **可微** | Warp 核可微；`diffsim_*` 示例走 **非 MJWarp** 求解器。 [MuJoCo Warp](./mujoco-warp.md) 步进的 AD **尚未接通**（issue #500） |
| **可扩展** | 模块化求解器与组件；可插拔自定义求解器，支持多物理扩展 |
| **资产** | `ModelBuilder` 导入 **URDF、MJCF、USD**；OpenUSD 聚合机器人与环境 |
| **求解器** | 见下表「求解器谱系」；公开求解器包括 Steel 等多种后端 + 内部 `coupled` 多求解器耦合 |
| **接触** | `CollisionPipeline.collide` 填充 `Contacts`（2026-09 文档；不再写 `Model.collide`）；多物理 **无穿透** 耦合见 SIGGRAPH 2026 [DAT](./paper-dat-divide-and-truncate.md)（Divide and Truncate / Planar-DAT） |
| **传感器** | 基于 `State` / `Contacts` 与 extended attributes 的观测管线 |

官方示例已覆盖 **G1 / H1 / ANYmal / Panda / Allegro**、布料与缆索、颗粒–机器人双向耦合、螺母螺栓 / RJ45 接触装配，以及 Kamino 四连杆与异构机构。

## 求解器谱系（`newton/_src/solvers`，2026-09-05 再核）

Newton 通过 PEP 562 懒加载导出 `SolverBase` 及下列后端；源码目录索引见 [newton-solvers-catalog](../../sources/sites/newton-solvers-catalog.md)。

| 子目录 | 类名 | 典型场景 | 备注 |
|--------|------|----------|------|
| `mujoco/` | `SolverMuJoCo` | 开链腿臂 RL、MJCF 资产、接触丰富操作 | **默认刚体主路径**（MuJoCo Warp） |
| `featherstone/` | `SolverFeatherstone` | 递推刚体 + 半隐式接触/粒子/肌肉 | 与 `semi_implicit` 核共享 |
| `xpbd/` | `SolverXPBD` | 位置基约束与接触原型 | XPBD 迭代 |
| `semi_implicit/` | `SolverSemiImplicit` | 通用半隐式体/粒子/肌肉积分 | 多物理基础核 |
| `vbd/` | `SolverVBD` | 可变形体、刚–软耦合 | Vertex Block Descent |
| `style3d/` | `SolverStyle3D` | 布料、服装仿真 | Style3D 管线 |
| `implicit_mpm/` | `SolverImplicitMPM` | 颗粒、雪、流体、刚–颗粒耦合、**刚性弹塑性** | MPM 连续介质；SIGGRAPH 2026 [Mixed MPM](./paper-mixed-mpm-stiff-elastoplasticity.md) 为 Newton 一等模块 |
| `kamino/` | `SolverKamino` | **闭链/任意拓扑** 约束多体 | PADMM；**BETA 1** — 见 [Kamino 论文](./paper-kamino.md) |
| `steel/` | `SolverSteel` | 异构机器人/任务批次、接触密集刚体仿真 | Skild AI × NVIDIA；[Steel 详解](./steel-newton-solver.md)，含异构评测口径 |
| `coupled/` | （内部 API） | 多求解器同场景耦合 | `solver_coupled.py`；非 `__all__` 公开导出 |

**选型口诀：** 纯开链 → `SolverMuJoCo`；布料 → Style3D/VBD；颗粒 → ImplicitMPM；四连杆/并联环 → Kamino（无闭环勿用）；位置基实验 → XPBD。

## 流程总览

```mermaid
flowchart LR
  subgraph Authoring["建模"]
    P[Python API] --> MB[ModelBuilder]
    URDF[URDF] --> IMP[Importer]
    MJCF[MJCF] --> IMP
    USD[USD] --> IMP
    IMP --> MB
  end

  MB -->|finalize| M[Model]

  subgraph Loop["仿真循环"]
    S[State] --> COL[CollisionPipeline.collide]
    COL --> CT[Contacts]
    CTL[Control] --> SOL[Solver]
    S --> SOL
    CT --> SOL
    SOL --> S2[Updated State]
  end

  M --> S
  S2 --> SNS[Sensors]
  CT --> SNS
  S2 --> V[Viewer]
```

典型步进：`ModelBuilder` 构建 → `Model` → 创建 Sensors 与 `CollisionPipeline`，分配 `State` / `Control` / `Contacts` → `collide` → `Solver.step` → 传感器与可视化。

## 源码运行时序图

以下时序基于官方仓库 `newton-physics/newton`（`main` 分支）中 `newton/examples/__main__.py`、`newton/examples/__init__.py`、`newton/examples/robot/example_robot_g1.py`、`newton/_src/sim/collide.py` 与 `newton/_src/solvers/mujoco/solver_mujoco.py` 核对整理：

```mermaid
sequenceDiagram
  autonumber
  participant CLI as newton/examples/__main__.py
  participant Runner as newton/examples/__init__.py
  participant Ex as Example (example_robot_g1.py)
  participant MB as ModelBuilder / Model
  participant Col as CollisionPipeline
  participant Sol as SolverMuJoCo (solver_mujoco.py)

  CLI->>Runner: main() 解析示例名并 runpy.run_module
  Ex->>Runner: newton.examples.init(parser) 创建 viewer 与 args
  Ex->>MB: add_usd() / replicate() / finalize() 构建 Model
  Ex->>Sol: SolverMuJoCo(model, ...) 初始化 mjw_model / mjw_data
  Ex->>MB: model.state() / control() 与 newton.eval_fk()
  Ex->>Col: CollisionPipeline(model) 分配 contacts
  Ex->>Ex: capture() 以 wp.ScopedCapture 录制 simulate() CUDA 图
  loop while viewer.is_running()
    Runner->>Ex: example.step()
    alt 已录制 CUDA 图
      Ex->>Ex: wp.capture_launch(self.graph)
    else 未录制
      Ex->>Col: collision_pipeline.collide(state_0, contacts)
      loop sim_substeps
        Ex->>Ex: state_0.clear_forces() 与 viewer.apply_forces()
        Ex->>Sol: step(state_0, state_1, control, contacts, sim_dt)
        Sol->>Sol: _apply_mjc_control / _convert_contacts_to_mjwarp
        Sol->>Sol: _mujoco_warp_step()
        Sol->>Sol: _update_newton_state() 写入 state_1
        Ex->>Ex: 交换 state_0 与 state_1
      end
    end
    Runner->>Ex: example.render() 提交状态与接触到 viewer
  end
```

关键复现入口：`python -m newton.examples robot_g1`（经 `newton/examples/__init__.py` 的 `main()` → `init()` → `run()` 驱动示例循环；若选 `--solver kamino` 则改由 `SolverKamino` 步进）。

## 工程实践

| 步骤 | 做法 |
|------|------|
| 安装 | `pip install "newton[examples]"`；源码 + uv 见官方 installation guide |
| 冒烟 | `python -m newton.examples` 或 `--list`；`--viewer gl\|usd\|rtx\|rerun\|viser\|null` |
| 机器人资产 | `robot_g1` / `robot_h1` / `robot_anymal_d`；策略回放 `robot_policy` |
| 多物理 | 布料走 Style3D / VBD（`cloth_*`）；颗粒 / 雪 / 水走 ImplicitMPM（`mpm_*`） |
| 约束机构 | Kamino 示例：`kamino_basic_fourbar`、`kamino_robot_anymal_d`；闭链理论与 BETA 状态见 [Kamino](./paper-kamino.md) |
| Isaac Lab | 官方 CTA 指向 `IsaacLab` 的 `feature/newton`；Lab 环境 preset 含 `newton_mjwarp` / `newton_kamino` |
| ROBOTIS K1 全身 | [Humanoid Skills 技术地图](../overview/robotis-humanoid-skills-nvidia-stack-technology-map.md)：同一 BeyondMimic 任务换 **Newton** 后端后真机平衡/接触优于默认 PhysX（厂商案例，非独立 benchmark） |
| 硬件 | NVIDIA Maxwell+、驱动 545+（CUDA 12）；无需本机 CUDA Toolkit；macOS 仅 CPU |

## 与相近工具的分工

| 工具 | 关系 |
|------|------|
| **[NVIDIA Warp](./nvidia-warp.md)** | 计算底座（`warp-lang`）；`warp.sim` 已弃用，由 Newton 接替 |
| **[MuJoCo Warp](./mujoco-warp.md)** | 主要刚体后端（`mujoco-warp`）；drop-in MuJoCo，PGS/PLUGIN 等有缺口，AD 未通 |
| **[MuJoCo](./mujoco.md)** | 学术接触建模标杆；Newton 通过 **MJWarp** 承接 MJCF 资产与 GPU 批量路径 |
| **[mjlab](./mjlab.md)** | **RL 训练框架**（Isaac Lab 风格 API + MJWarp）；Newton 是更底层的**通用物理引擎**，不限于 manager-based RL |
| **[Isaac Lab](./isaac-gym-isaac-lab.md)** | Omniverse/PhysX 主线；Newton 作为可选/并行物理后端探索（官方教程与 `feature/newton` 分支） |
| **[OmniSim](./omnisim.md)** | Webots fork 把 Newton **当成唯一后端并删除 ODE**；默认 MuJoCo Warp + VBD，面向编码代理 HTTP/MCP |
| **[MuJoCo MJX](./mujoco-mjx.md)** | JAX 上 MJCF 对齐实现；Newton 侧强调 Warp + 多求解器 + USD |
| **[NVIDIA Cosmos](./nvidia-cosmos.md)** | **学习式**世界基础模型（视频 / 动作 / 推理）；不替代接触求解。官方说法：Omniverse/Newton 出仿真，Cosmos Transfer 再做照片级翻译 |

## 局限与风险

- 生态仍新：相对 MuJoCo 经典 CPU 栈与 Isaac Lab 工业管线，第三方任务库、基准与 Sim2Real 案例积累更少。
- **硬件**：有意义的 GPU 路径依赖 NVIDIA GPU（macOS 仅 CPU）。
- 与 [mjlab](./mjlab.md) 等「已包装好的 RL 环境」相比，Newton 更偏**引擎层**，上手需理解 `ModelBuilder` / `CollisionPipeline` / `Solver` 抽象。
- 多求解器并存意味着 **feature parity 不自动成立**：选 ImplicitMPM / Style3D / Kamino 前先对任务所需接触与可微路径做核对；Kamino 当前为 **BETA**，不宜作为无闭环系统的默认后端。

## 关联页面

- [FlashNeRD](./paper-flashnerd.md) — 有界流式神经动力学与 65536 环境 PPO 吞吐，区分独立/混合求解。

- [水弹性触觉仿真](./tactilesim-newton.md)：Newton 1.9 的同一压力模型同时支持接触求解与 `SensorTactile` 变形读数；Sharpa 回放示例不执行闭环求解。

- [DrakeWarp](drake-warp.md)：基于 NVIDIA Warp 的可选刚体前向接触求解器；当前固定提交不支持通过 step 求梯度。

- [Schaeffler × NVIDIA 执行器数字孪生（2026-10-21）](../../sources/blogs/schaeffler_newton_digital_twin_2026-10-21.md) — Schaeffler 执行器作为 Newton 的独家基础组件；新闻稿未给出定量结果
- [DAT（多物理无穿透接触）](./paper-dat-divide-and-truncate.md) — 刚–软–壳–杆统一碰撞/接触后处理
- [Mixed MPM（刚性弹塑性）](./paper-mixed-mpm-stiff-elastoplasticity.md) — `SolverImplicitMPM` 混合离散与刚体双向耦合
- [Particles4All](./particles4all.md) — 浏览器 WebGPU 统一粒子 PBD 对照（非 Newton 组件）
- [Lightwheel RoboFinals](./lightwheel-robofinals.md) — Newton-native 全栈工业评测 benchmark
- [Kamino（闭链 GPU 求解器论文）](./paper-kamino.md) — `SolverKamino` 算法与 RL 实证
- [Steel：异构机器人刚体求解器](./steel-newton-solver.md) — Skild AI/NVIDIA 联合项目，单任务与混合任务的仿真吞吐比较

- [NVIDIA Warp](./nvidia-warp.md) — JIT 计算层；本引擎站在其上
- [MuJoCo Warp](./mujoco-warp.md) — 主要刚体后端
- [MuJoCo（物理引擎）](./mujoco.md)
- [mjlab](./mjlab.md) — Isaac Lab API + MJWarp 的 RL 框架
- [MuJoCo MJX](./mujoco-mjx.md)
- [Isaac Gym / Isaac Lab](./isaac-gym-isaac-lab.md)
- [NVIDIA Omniverse](./nvidia-omniverse.md)
- [NVIDIA Cosmos](./nvidia-cosmos.md) — 学习式 WFM；与本引擎组成 Physical AI 仿真两侧
- [MuJoCo vs Isaac Sim](../comparisons/mujoco-vs-isaac-sim.md)
- [仿真器选型指南（Query）](../queries/simulator-selection-guide.md)
- [Reinforcement Learning](../methods/reinforcement-learning.md)
- [Sim2Real](../concepts/sim2real.md)
- [OmniSim](./omnisim.md) — Newton 唯一后端的代理原生仿真器
- [RoboSimStudio](./robosimstudio.md) — 基于 Newton、面向机器人操作任务 Real2Sim 的交互式 Agentic Robotics 工具包
- [Adams vs MuJoCo vs Isaac Sim：三类物理问题选型](../comparisons/adams-vs-mujoco-vs-isaac-sim-three-problem-types.md) — Newton 在 Adams / MuJoCo / Isaac Sim 三类问题选型中的位置
- [Robot Simulation Integration · 机器人仿真环境集成](../methods/robot-simulation-integration.md)：了解将多求解器物理引擎、机器人模型与控制接口集成为仿真环境的方法。

## 参考来源

- [newton-physics 仓库归档](../../sources/repos/newton-physics.md)
- [Newton 求解器目录再核](../../sources/sites/newton-solvers-catalog.md)
- [DAT arXiv 2604.15513](../../sources/papers/dat_arxiv_2604_15513.md)
- [Mixed MPM SIGGRAPH 2026](../../sources/papers/mixed_mpm_siggraph_2026.md)
- [Kamino arXiv 2603.16536](../../sources/papers/kamino_arxiv_2603_16536.md)
- [NVIDIA/warp 仓库归档](../../sources/repos/nvidia-warp.md)
- [mujoco_warp 仓库归档](../../sources/repos/mujoco-warp.md)
- [NVIDIA Developer：Newton Physics](../../sources/sites/nvidia-newton-physics.md)
- [Newton 官方文档 Overview](../../sources/sites/newton-physics-docs-overview.md)
- [具身智能研究室：训练栈分层解读](../../sources/blogs/wechat_embodied_ai_lab_robot_training_stack_layers_2026.md)
- [RoboFinals Newton-native 媒体文](../../sources/sites/lightwheel_robofinals_newton_native_benchmark.md)
- [OmniSim 仓库归档](../../sources/repos/omnisim.md) — Newton 作为唯一后端的仿真器案例
- [human five · Humanoid Skills（ROBOTIS K1 Newton 案例）](../../sources/blogs/wechat_human_five_robotis_humanoid_skills_nvidia_stack_2026-09-28.md)
- [RoboSimStudio 仓库归档](../../sources/repos/robosimstudio.md)
- [Steel 官方报告归档](../../sources/sites/steel-skild-ai.md)
- [Steel 在 Newton 中的源码归档](../../sources/repos/steel-newton.md)

## 推荐继续阅读

- [Newton 官方文档 Overview](https://newton-physics.github.io/newton/stable/guide/overview.html)
- [Newton GitHub](https://github.com/newton-physics/newton)
- [NVIDIA：Newton Physics 产品页](https://developer.nvidia.com/newton-physics)
- [Introduction tutorial](https://newton-physics.github.io/newton/stable/tutorials/00_introduction.html)
- [MuJoCo Warp](./mujoco-warp.md)
- [NVIDIA Warp 文档](https://nvidia.github.io/warp/stable/)
