---
type: concept
tags: [simulation, mujoco, isaac-lab, genesis, mjlab, soft-body, sim2real, physics-engine, reinforcement-learning]
status: complete
updated: 2026-12-14
original:
  - ../../sources/blogs/wechat-embodied-simulation-runtime-layers-2026-12-13.md
  - ../../sources/blogs/mandarobotics_comparing_physics_engines_reading.md
  - ../../sources/papers/mujoco_reading_official_docs_computation_overview.md
  - ../../sources/repos/isaac_sim_reading_docs_readme_is01.md
  - ../../sources/sites/openusd_usdphysics_spec.md
related:
  - ../overview/robot-training-stack-layers-technology-map.md
  - ../queries/simulator-selection-guide.md
  - ../queries/simulation-physics-fidelity.md
  - ../comparisons/mujoco-vs-isaac-sim.md
  - ../concepts/sim2real.md
  - ../concepts/simulation-evaluation-infrastructure.md
  - ../entities/isaac-sim.md
  - ../entities/isaac-lab.md
  - ../entities/mujoco.md
  - ../entities/mjlab.md
  - ../entities/mujoco-playground.md
  - ../entities/genesis-sim.md
  - ../entities/newton-physics.md
  - ../entities/mandarobotics-physics-engine-comparison.md
  - ../entities/humanoid-motion-intelligence.md
  - ../formalizations/ode-solving-methods.md
sources:
  - ../../sources/blogs/wechat-embodied-simulation-runtime-layers-2026-12-13.md
  - ../../sources/blogs/mandarobotics_comparing_physics_engines_reading.md
  - ../../sources/papers/mujoco_reading_official_docs_computation_overview.md
  - ../../sources/repos/isaac_sim_reading_docs_readme_is01.md
  - ../../sources/sites/openusd_usdphysics_spec.md
  - ../../sources/blogs/wechat_realxiaoze_robot_simulation_stack_2026-09-20.md
  - ../../sources/blogs/mandarobotics_comparing_physics_engines_2026-10-05.md
summary: "机器人仿真按物理计算、场景平台、学习框架三层分工；选型须区分吞吐量与单步延迟、软接触与软体建模，并用 Sim2Real 三问与四问清单衡量真机价值而非峰值 FPS。"
---

# 机器人仿真三层分工（Physics / Platform / Learning）

## 一句话定义

**机器人仿真三层分工**按职责将仿真栈解耦为 **物理引擎**（动力学/碰撞/接触）、**仿真平台**（资产/传感器/渲染/中间件接口）与 **学习框架**（观测/奖励/课程/策略训练）；渲染逼真不等于物理准确，切换任一层后端都必须重验导出参数与接触特性。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 仿真策略迁移真机的工程主线 |
| RL | Reinforcement Learning | 通过与环境交互学习策略的范式 |
| GPU | Graphics Processing Unit | 大规模并行仿真与学习的算力基础 |
| PhysX | NVIDIA PhysX | Isaac 线常用的 GPU 刚体/柔体物理引擎 |
| MJX | MuJoCo JAX | MuJoCo 的 JAX 批量后端 |
| FEM | Finite Element Method | 有限元，软体形变常用数值方法 |
| MPM | Material Point Method | 物质点法，Genesis 等支持的软体/流体求解路线 |
| DR | Domain Randomization | 训练中随机化物理/感知参数以提升鲁棒性 |
| ROS | Robot Operating System | 机器人中间件；Gazebo 等常经 ROS 2 联调 |

## 为什么重要？

- **避免混层选型：** 把「接触算不准」归咎于学习框架，或把「训练慢」归咎于物理引擎，都会浪费排错时间。
- **任务决定权重：** 抓取要对象与渲染；行走更敏感于电机与接触；软体任务还要材料模型——三层能力须 **放回具体任务** 衡量。
- **真机才是终判：** GPU 并行与视觉扩展了仿真用途，但 **policy 能否通过真机测试** 才是项目级进度指标；仿真分数需用真机失败案例校验。

## 核心原理

### 三层对照

| 层次 | 主要处理什么 | 代表性工具 |
|------|--------------|------------|
| **① 物理计算** | 动力学、碰撞、接触、材料形变；底层常归结为 **ODE/DAE 时间推进**（见 [ODE 求解决策链](../formalizations/ode-solving-methods.md)） | [MuJoCo](../entities/mujoco.md)、PhysX、[Newton](../entities/newton-physics.md)、[Genesis](../entities/genesis-sim.md) 内部求解器 |
| **② 场景与系统仿真** | 机器人/物体、渲染、传感器、控制程序连接 | [Isaac Sim](../entities/isaac-sim.md)、Gazebo、SAPIEN、Genesis |
| **③ 学习与任务组织** | 观测、动作、奖励、随机化、训练与评测 | [Isaac Lab](../entities/isaac-lab.md)、[mjlab](../entities/mjlab.md)、[MuJoCo Playground](../entities/mujoco-playground.md)、ManiSkill |

以抓取为例：**物体是否滑落** → ①；**相机看到什么** → ②；**policy 如何学习** → ③。

### Isaac Sim 与 Isaac Lab

- **Isaac Sim：** 回答「世界怎样运行」——场景、物理、渲染、传感器、控制联调；**不必**先训练 policy。
- **Isaac Lab（2.x 主流）：** 在 Sim 能力之上组织 RL/IL 工作流（观测/奖励/重置）。
- **Isaac Lab 3.0 Early Access：** 进一步拆分物理/渲染/可视化，支持 PhysX、Newton/MuJoCo-Warp；部分流程可不启完整 Sim——**早期访问，任务兼容性须自验**。

### 吞吐量、延迟与框架模块化

- **总吞吐量**（多 env 合计 steps/s）≠ **单 env 单步延迟**；完整训练还含渲染、policy 推理、参数更新、环境重置。
- 检查控制器可能只需少量 env；训练 policy 则需要 **高采样量** 与合理 **任务分布/随机化**。
- [Isaac Lab](../entities/isaac-lab.md)、[mjlab](../entities/mjlab.md) 等把 obs/reward/curriculum **组件化**，避免每任务复制一套代码——环境定义正成为可维护的研究资产（参见 [训练栈分层地图](../overview/robot-training-stack-layers-technology-map.md)）。

### 软接触 vs 软体建模

| 概念 | 含义 | 典型场景 |
|------|------|----------|
| **软接触** | 接触面允许压入，按压入/相对运动算力；**物体仍可刚体** | 刚性抓取、足地接触参数化 |
| **软体模型** | 物体自身形变（FEM、粒子、flex 单元等） | 海绵、线缆、布料、流体 |

- MuJoCo 3.0 **flex / elastic cable**；Genesis **FEM/MPM/粒子** 等同平台多求解器。
- **后端 parity 须查：** MJX 功能表仍列 flex 不支持；MuJoCo Warp 的 flex 支持完善中——原生 MuJoCo 能力 ≠ 每种 GPU 实现完整支持。
- 软体任务要把 **材料测量**（弯曲刚度、摩擦等）纳入研发；若任务关键是布料形变，**仅 DR 刚体质量/摩擦补不上缺失形变**。

## 流程总览

```mermaid
flowchart TB
  subgraph L3["③ 学习与任务组织"]
    LAB["Isaac Lab / mjlab / Playground"]
  end
  subgraph L2["② 场景与系统仿真"]
    SIM["Isaac Sim / Gazebo / SAPIEN / Genesis World"]
  end
  subgraph L1["① 物理计算"]
    PHY["MuJoCo / PhysX / Newton / Genesis solvers"]
  end
  L3 --> L2
  L2 --> L1
  L3 -->|"观测·奖励·重置"| POL["Policy 训练 / 评测"]
  L2 -->|"渲染·传感器·ROS"| SYS["系统联调 / 数据采集"]
  L1 -->|"接触·执行器·形变"| DBG["失败定位 / sim2sim"]
```

## 从源码判定：仿真每一步到底谁在算

[具身智能研究室的仿真分层文章](../../sources/blogs/wechat-embodied-simulation-runtime-layers-2026-12-13.md)给出了一个实用判断：**源码里出现同一个项目名，并不能证明两套仿真用了同一套求解器。** 沿着前向物理步追踪实际调用，再区分以下三种关系。

| 关系 | 代表路径 | 不应推断 |
| --- | --- | --- |
| 运行时调用 | Isaac Lab 选 Newton 的 MuJoCo Warp 路径；mjlab 直接接入 MuJoCo Warp。ManiSkill 的任务经 SAPIEN 使用 PhysX | 换框架就一定换了接触后端 |
| 模型导入 | 文章以 Genesis 通过 MuJoCo 解析 MJCF 为例；进入运行循环后由 Genesis 求解刚体，布料示例另可走 Libuipc 耦合 | 能读取 MJCF 就沿用 MuJoCo 动力学 |
| 源码或算法复用 | Alloy 组合 Newton 的 VBD/MPM、MuJoCo Warp／CPU MuJoCo 与自己的 DFSPH；NablaEngine 在自有 CUDA 内核中计算动力学与反向梯度 | 复用代码就必然在每步调用上游库 |

[SuperDex 官方仓库](https://github.com/facebookresearch/project_superdex)也是分层的，但下层接触由其自研 Physics 模块计算。把任务、场景和求解分开，是职责划分，不要求每种产品只属于其中一层。

### 源码运行时序图：Newton G1 示例

```mermaid
sequenceDiagram
    autonumber
    participant L as 示例 step
    participant B as 已选中的求解器
    participant S as 状态缓冲区
    alt 已捕获 GPU Graph
        L->>L: 调用 capture_launch 重放模拟操作
    else 普通执行
        L->>L: 调用 simulate
    end
    loop 每个物理子步
        L->>B: solver.step 输入状态、控制、接触和步长
        B->>S: 写入下一状态
        L->>S: 交换当前与下一状态
    end
```

按 [Newton 固定源码](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/robot/example_robot_g1.py)静态核对：示例按 60 帧／仿真秒配置，MuJoCo Warp 默认 6 子步（约 2.78 ms），Kamino 4 子步（约 4.17 ms）；这是该示例的设置，不是求解器默认性能。在比较接触模型前，应先统一物理步长、脚底碰撞几何、摩擦和控制频率。若只在两套框架之间切换且后端都用 MuJoCo Warp，优先检查观测、动作缩放、控制和重置差异，不要声称已完成独立后端验证。固定控制序列的开环回放也不能替代闭环测试。

## 工程实践

### Sim2Real 验收三问

判断一次迁移是否「真进展」，沿下列顺序：

1. **物理过程能否对得上** — 滑移、夹稳、接触力是否合理？
2. **真机能否完成任务** — 成功率与误差阈值（如 cm/° 级）是否满足大纲？
3. **换条件后能否稳定** — 换物体/地面、连续运行、失败后能否恢复？

**MuJoCo Playground 公开真机样例（须连同条件解读）：**

| 任务 | 报告结果 | 关键条件 |
|------|----------|----------|
| Franka 物块姿态调整 | 85.7%（35 次） | 位置 3 cm、角度 10° 阈值 |
| Franka 图像抓方块 | 12/12 | 2D 平面、简化动作空间 |
| LEAP 手连续转方块 | 中位 3.5 次旋转后失败 | 连续操作仍易卡住 |

论文 **「零样本迁移」** 通常指真机上无继续学习；团队仍可能做过硬件测量与模型校准。**训练 wall-clock 几分钟 ≠ 项目总周期。**

### 观测/动作接口对齐

部署观测须在真机可获得；目标位姿、位置增量、力矩对应不同控制栈；关节顺序、坐标系、动作缩放、控制频率与 **延迟** 须一致并纳入测试。

常见 gap 叠加：物理（质量/摩擦/电机）、感知（相机/噪声）、任务（新物体/初始条件）。先 **测量与校准**，再 **有依据的 DR**。

### 选型四问（比峰值 FPS 更实用）

1. **第一个任务多久能跑通？**
2. **失败能否定位？**（MuJoCo 执行器/接触可视化 vs 黑盒 GPU 栈）
3. **换一台设备要改什么？**
4. **模型与部署代码是否有人持续维护？**

**排错与搭建时间计入平台成本。** 可共享资产：校准模型、可复现 train/deploy 配置、真机失败固定测试用例。

### 跨引擎验证示例：成功率不是全部

[Manda Robotics 的四引擎比较](../entities/mandarobotics-physics-engine-comparison.md)提供了一个具体例子：同一 Panda 和共同控制器下，各引擎可在一些粗任务上取得相同成败，却出现不同接触力、物体路径与 tracking error；软体表现更依赖求解器和耦合实现。它没有真机 ground truth，说明的是配置差异和评测敏感性，而不是引擎精度名次。换后端时，应先核对导入质量/惯量/碰撞与接触族，再联合观察成功、轨迹、接触负载和重复性。

### 按任务选入口（简表）

| 任务类型 | 优先关注 |
|----------|----------|
| 移动机器人系统联调 | 场景、传感器、ROS 接口（Gazebo 等） |
| 大规模运动控制学习 | 并行物理、执行器建模、现成部署项目（Isaac Lab、[mjlab](../entities/mjlab.md)、Unitree 线） |
| 视觉操作 | 对象多样性、渲染、数据采集（ManiSkill、Isaac 遥操作） |
| 软体交互 | 材料模型、求解器支持与 GPU parity |

更完整的 locomotion 三选一与六层训练栈，见 [仿真器选型指南](../queries/simulator-selection-guide.md) 与 [训练栈分层地图](../overview/robot-training-stack-layers-technology-map.md)。

## 局限与风险

- **更强模型 ≠ 更少 sim bias：** 通用模型可能更充分学到仿真偏差；data-driven 仿真（如 PhysTwin 从 RGB-D 视频估参数）是补充路线，不是自动消除 gap。
- **仿真评测须真机校验：** 测试场景若无法预测真机失败，高仿真分数不能单独说明部署质量（见 [仿真评测基础设施](simulation-evaluation-infrastructure.md)）。
- **换后端须重验：** Newton、Isaac Lab 3.0、MuJoCo-Warp 等组合能力在演进；接触、执行器与数值设置要重新检查。
- **本文是策展框架，非性能榜单** — 数值与版本以各项目官方为准。

## 关联页面

- [Physical AI 的发展方向](../entities/article-where-physical-ai-is-heading.md) — 作者关于仿真数据规模化和落地经济性的预测
- [Manda Robotics：机器人仿真物理引擎比较](../entities/mandarobotics-physics-engine-comparison.md) — matched-scene 对照与结果边界

- [训练栈分层技术地图](../overview/robot-training-stack-layers-technology-map.md) — 六层互补视角（大平台 / sim2sim / 任务入口 / 异构运行时 / 连接器 / 闭环评估）
- [仿真器选型指南（locomotion）](../queries/simulator-selection-guide.md)
- [仿真物理保真度链路选型指南](../queries/simulation-physics-fidelity.md) — 该闭环的几何/URDF → 刚体动力学 → 接触/摩擦 → 执行器四层保真度，都落在本页「物理引擎」这一层内部；换物理后端时要重验的正是这四层
- [MuJoCo vs Isaac Sim](../comparisons/mujoco-vs-isaac-sim.md)
- [Sim2Real](sim2real.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md) — 同源 GitHub 知识库入口
- [NIDAR](../entities/paper-nidar.md) — 由 RGB 估计伪 NIR 并校准，为仿真点云合成 LiDAR 强度样信号（传感器渲染层实例）
- [机器人数字孪生](./digital-twin.md) · [机器人建模与数字孪生纵深路线](../../roadmap/depth-robot-modeling-digital-twin.md) — 三层仿真如何承接 CAD/描述格式并迈向 SIL/HIL 双向孪生闭环

## 参考来源

- [公众号原文核对：MuJoCo、Newton、Genesis、Isaac Lab，具身智能仿真到底分几层？](../../sources/blogs/wechat-embodied-simulation-runtime-layers-2026-12-13.md)

- [Manda Robotics 四引擎基准与伴随原理通读](../../sources/blogs/mandarobotics_comparing_physics_engines_reading.md) — 核实三层解耦、软/硬接触源码差异、刚柔耦合参数与单机/GPU 并行性能反转
- [MuJoCo 官方计算概览文档通读](../../sources/papers/mujoco_reading_official_docs_computation_overview.md)
- [Isaac Sim 官方 README 与文档首页通读](../../sources/repos/isaac_sim_reading_docs_readme_is01.md)
- [OpenUSD UsdPhysics 官方规范通读](../../sources/sites/openusd_usdphysics_spec.md)
- [RealXiaoze：机器人仿真三层分工（微信公众号）](../../sources/blogs/wechat_realxiaoze_robot_simulation_stack_2026-09-20.md)
- [Manda Robotics 原始条目索引](../../sources/blogs/mandarobotics_comparing_physics_engines_2026-10-05.md)

## 推荐继续阅读

- [Isaac Lab 文档](https://isaac-sim.github.io/IsaacLab/) — 大平台 + 学习框架官方入口
- [MuJoCo Playground](https://playground.mujoco.org/) — 任务入口与真机部署案例
- [Genesis 官方文档](https://genesis-world.readthedocs.io/) — 多求解器与软体示例（以官网为准）
