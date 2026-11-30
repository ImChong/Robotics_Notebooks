---
type: overview
tags: [autonomous-driving, racing, drift, reinforcement-learning, mpc, f1tenth, carla, open-source]
status: complete
updated: 2026-11-30
related:
  - ../tasks/autonomous-car-racing.md
  - ../concepts/autonomous-drifting-control.md
  - ../comparisons/grip-racing-vs-drifting-control.md
  - ../methods/reinforcement-learning.md
  - ../methods/model-predictive-control.md
  - ../entities/open-source-games.md
  - ../entities/f1tenth-gym.md
  - ../entities/barc.md
  - ../entities/drift-drl.md
  - ../entities/xcar-rlgpu.md
  - ../entities/drive-game.md
  - ../entities/nordschleife-racer.md
  - ../entities/starter-kit-racing.md
  - ../entities/apexdrive-ai.md
  - ../entities/carla.md
  - ../concepts/sim2real.md
  - ../overview/sim-platforms-decade-technology-map.md
  - ../overview/autonomous-driving-core-algorithms-series.md
  - ../../roadmap/depth-car-racing.md
sources:
  - ../../sources/papers/racing_drift_rl_open_source_landscape.md
  - ../../sources/papers/betz_2022_autonomous_racing_survey.md
  - ../../sources/repos/xcar_rlgpu.md
  - ../../sources/repos/drift_drl.md
  - ../../sources/repos/learning_mpc.md
  - ../../sources/repos/gym_khana.md
  - ../../sources/repos/barc.md
  - ../../sources/repos/doa.md
  - ../../sources/repos/drift_mpc_ackermann.md
  - ../../sources/repos/f1tenth_gym.md
  - ../../sources/repos/autonomous_f1tenth.md
  - ../../sources/repos/carla.md
  - ../../sources/repos/drive_game.md
  - ../../sources/repos/nordschleife_racer.md
  - ../../sources/repos/starter_kit_racing.md
  - ../../sources/repos/selfdriving-car.md
original:
  - ../../sources/papers/racing_drift_rl_open_source_landscape.md
  - ../../sources/papers/betz_2022_autonomous_racing_survey.md
summary: "赛车/漂移与纽北驾驶开源景观：RL/MPC/F1TENTH 训练栈 + 浏览器 Three.js 驾驶引擎（drive-game、nordschleife-racer、starter-kit-racing）+ 2D Neuroevolution 教学仿真（ApexDrive AI），按仿真后端与控制范式分组选型。"
---

# 赛车漂移强化学习开源景观

> **本页定位：** 将用户指定的 10 个 GitHub 仓库整理为可按 **复现目标** 检索的地图；**不**替代各仓 README，也**不**固化 star 数。

## 一句话定义

> 赛车与漂移研究的工程分叉主要在三层：**用什么仿真**（轻量 f1tenth_gym vs 高保真 CARLA vs ROS/Gazebo 全栈 vs **浏览器自研物理**）、**用什么控制**（端到端 RL vs 学习 MPC vs 显式轮胎模型 NMPC）、**是否上真机**（BARC / F1TENTH / 自研 1:10）。先选对层，再选仓库（完整学习路线见 [AI 竞速赛车纵深路线](../../roadmap/depth-car-racing.md)）。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 从交互中学习漂移/竞速策略 |
| MPC | Model Predictive Control | 滚动时域优化；LMPC/NMPC 见下文 |
| LMPC | Learning Model Predictive Control | 用历史轨迹样本集在线改进终端约束与代价 |
| IWD | Individual Wheel Drive | 四轮独立驱动，利于漂移机动 |
| F1TENTH | — | 1/10 自主竞速国际标准平台与社区 |
| CARLA | Car Learning to Act | UE 城市驾驶开源仿真器 |
| SB3 | Stable-Baselines3 | Gym-Khana 默认 RL 库 |
| Sim2Real | Simulation to Real | 仿真策略迁移真车 |

## 为什么重要

- **避免选错版本与后端：** 漂移与竞速 GitHub 仓库常常强绑定特定 CARLA 自定义包（如 `drift_drl` 锁定 0.9.5、`DOA` 锁定 0.9.14）或特定 ROS 发行版，缺乏全局地图时很容易反复踩环境构建坑。
- **连通「不漂移抓地」与「极限漂移」生态：** 同一批测试床既支撑 `LearningMPC` / `f1tenth_gym` 这类抓地最小圈速优化，也覆盖 `xcar-rlgpu` / `drift_drl` / `Gym-Khana` 等大侧偏角稳定控制。

## 核心原理：仿真后端与控制范式分层 landscape

```mermaid
flowchart TB
  subgraph sim ["仿真后端"]
    FG[f1tenth_gym 轻量动力学]
    CL[CARLA 城市场景]
    GZ[Gazebo Garden + ROS2]
    GPU[xcar-rlgpu 自研 GPU 向量化]
  end
  subgraph ctrl ["控制范式"]
    RL[端到端深度 RL]
    LMPC[Learning MPC 在线迭代]
    NMPC[非线性 MPC + 摩擦估计]
    ROS[经典 ROS 全栈 + 云数据]
  end
  FG --> GK[Gym-Khana SB3]
  FG --> LM[LearningMPC ROS]
  CL --> DD[drift_drl ICRA20]
  CL --> DOA[DOA 障碍漂移]
  GZ --> AF[autonomous_f1tenth]
  GPU --> XC[xcar-rlgpu]
  LMPC --> LM
  NMPC --> DMA[drift-mpc-ackermann]
  ROS --> BR[BARC 硬件平台]
```

## 10 项开源栈速查

| 项目 | 核心贡献（归纳） | 仿真/硬件 | 开源 | 本站页 |
|------|------------------|-----------|------|--------|
| **xcar-rlgpu** | GPU 并行 IWD 漂移 RL + 域随机化 | 自研向量化 + rl_games | 已开源 MIT | [xcar-rlgpu](../entities/xcar-rlgpu.md) |
| **drift_drl** | CARLA 高速漂移 DRL 经典基线（ICRA 2020） | CARLA **0.9.5 定制包** | 已开源 MIT | [drift-drl](../entities/drift-drl.md) |
| **LearningMPC** | F1/10 在线 LMPC 逐圈缩短圈速 | UPenn ROS racecar_simulator | 已开源 | 本页 |
| **Gym-Khana** | f1tenth_gym + SB3/wandb 漂移课程学习 | f1tenth_gym | 已开源 MIT | 本页 |
| **BARC** | 伯克利 1/10 全栈：ROS + 硬件 + 云数据 | 真机 RC | 已开源 MIT | [barc](../entities/barc.md) |
| **DOA** | CARLA 突发障碍漂移避障 DRL | CARLA 0.9.14 | 已开源 MIT | 本页 |
| **drift-mpc-ackermann** | 低 μ 面 Ackermann 漂移 NMPC | 1:10 + ROS 2 Jazzy | 已开源 MIT | 本页 |
| **f1tenth_gym** | 社区标准 1/10 Gym 仿真 | 纯 Python | 已开源 MIT | [f1tenth-gym](../entities/f1tenth-gym.md) |
| **autonomous_f1tenth** | CARES RL + Gazebo 仿真/真车 | F1TENTH + ROS 2 | 已开源 | 本页 |
| **CARLA** | 城市 AD 仿真基础设施 | UE 城市 | 已开源 MIT | [carla](../entities/carla.md) |

## 浏览器纽北 / 赛道驾驶引擎（补充）

> 下列项目面向 **人类可玩模拟器 / 引擎源码阅读**，默认 **无 Gym RL API**；轮胎与悬挂实现可对照 MPC/漂移研究，但不宜与上表训练栈直接混比圈速。

| 项目 | 核心贡献（归纳） | 运行形态 | 开源 | 本站页 |
|------|------------------|----------|------|--------|
| **drive-game** | OSM/DEM 真几何纽北 + **240 Hz** Pacejka 物理；Web/Android | [drive-game.pages.dev](https://drive-game.pages.dev) 可本地 `npm run dev` | 已开源 MIT | [drive-game](../entities/drive-game.md) |
| **nordschleife-racer** | TS 程序化纽北 + 漂移物理 + Supabase 多人/榜 | 玩：[yassin.app](https://yassin.app)；仓为引擎切片 | 引擎 MIT；GLB/后端未入库 | [nordschleife-racer](../entities/nordschleife-racer.md) |
| **starter-kit-racing** | Kenney Godot→JS 街机移植；GridMap 编辑器 | [Pages 在线](https://mrdoob.github.io/Starter-Kit-Racing/)；CDN 零构建 | 已开源 MIT | [starter-kit-racing](../entities/starter-kit-racing.md) |
| **ApexDrive AI** | 2D 射线感知 + NumPy MLP + GA Neuroevolution；7 赛道 GUI/无头训练 | Pygame + NumPy | 已开源（无 LICENSE 文件） | [apexdrive-ai](../entities/apexdrive-ai.md) |
| **SuperTuxKart** | GPL 卡丁车；Git code + SVN assets；趣味物理、在线多人 | 原生 Linux/Win/macOS/Android/Switch；Releases **1.5** | 已开源 GPL | [supertuxkart](../entities/supertuxkart.md) |

```mermaid
flowchart LR
  subgraph browser ["浏览器引擎"]
    DG[drive-game<br/>OSM 真几何 240Hz]
    NR[nordschleife-racer<br/>程序化纽北 多人]
    SK[starter-kit-racing<br/>GridMap 街机]
  end
  subgraph native ["原生开源竞速"]
    STK[SuperTuxKart<br/>GPL 卡丁 多人]
  end
  subgraph research ["科研训练栈"]
    FG[f1tenth_gym]
    CL[CARLA drift_drl]
  end
  browser -.->|"轮胎/悬挂可读性"| research
```

## 按复现目标选入口

| 你的首要目标 | 建议起点 | 常见坑 |
|-------------|----------|--------|
| 最快跑通 1/10 竞速/漂移 RL | [f1tenth_gym](../entities/f1tenth-gym.md) → [Gym-Khana](https://github.com/TeoIlie/Gym-Khana) | 轮胎参数与地图坐标系；Mac 渲染 OpenGL |
| GPU 大规模并行漂移训练 | [xcar-rlgpu](../entities/xcar-rlgpu.md) | 需 CUDA + submodule rl_games |
| 复现 CARLA 经典漂移论文 | [drift-drl](../entities/drift-drl.md) | **必须**下载作者 0.9.5 build，非 pip CARLA |
| CARLA 较新版本 + 障碍漂移 | [DOA](https://github.com/ustcly/DOA) | 0.9.14 与 drift_drl 环境不通用 |
| 模型驱动漂移（非 RL） | [drift-mpc-ackermann](https://github.com/Gelminaio/drift-mpc-ackermann) | ROS 2 Jazzy 多机分布式；摩擦估计调参 |
| 学习 MPC 缩圈 | [LearningMPC](https://github.com/mlab-upenn/LearningMPC) | ROS1 catkin + OSQP 工具链 |
| 真机 1/10 全栈 | [barc](../entities/barc.md) | 硬件 BOM + Odroid 刷机 + ROS 版本 |
| ROS 2 + Gazebo RL | [autonomous_f1tenth](https://github.com/UoA-CARES/autonomous_f1tenth) | 源码构建 Gazebo Garden + fork gz-sim |
| 城市 AD 通用仿真 | [carla](../entities/carla.md) | 漂移专用仓往往锁定**旧版** CARLA |
| 本地可 fork 的纽北模拟器 | [drive-game](../entities/drive-game.md) | `npm run dev`；非 RL 环境 |
| 读漂移/多人引擎源码 | [nordschleife-racer](../entities/nordschleife-racer.md) | 完整游玩靠 yassin.app；车模不在仓内 |
| 最小 Three.js 街机赛车样板 | [starter-kit-racing](../entities/starter-kit-racing.md) | arcade 物理非 Pacejka；CDN 离线需改 importmap |
| 理解 Neuroevolution 连续控制（零 DL 框架） | [apexdrive-ai](../entities/apexdrive-ai.md) | 2D 拓扑非 3D AD；GA 样本效率低于现代 RL |

## RL vs MPC：如何读这条线

- **RL 路线**（drift_drl、DOA、Gym-Khana、xcar-rlgpu、autonomous_f1tenth）假设奖励/课程能塑造侧滑稳定域，优势是模型误差容忍度高，代价是样本与 Sim2Real 成本高。
- **MPC 路线**（LearningMPC、drift-mpc-ackermann）显式用自行车模型 + 轮胎力饱和；优势是可解释与约束安全，代价是模型辨识与实时求解。
- **BARC** 更偏 **教学/研究全栈**：漂移只是能力之一，价值在硬件、数据闭环与 ROS 工程习惯。
- **浏览器引擎**（drive-game、nordschleife-racer、starter-kit-racing）提供 **轮胎/街机物理** 的可读实现与可玩 demo，适合对照直觉或快速 Web 原型，但需自行封装才适合 RL 训练。

## 工程实践

- **起步顺序建议：** 纯代码/RL 初学者从 [F1TENTH Gym](../entities/f1tenth-gym.md)（抓地）或 [xcar-rlgpu](../entities/xcar-rlgpu.md)（GPU 漂移）开始；真机科研教学团队优先选 [BARC](../entities/barc.md) 或 F1TENTH 硬件平台；有视觉/交通参与者需求再搭建 [CARLA](../entities/carla.md)（注意版本锁定）。
- **切勿跨仓混比圈速：** 不同仿真器的轮胎模型（Pacejka vs CommonRoad Single-Track vs PhysX）、时间步长与摩擦上限不同，只能在同一个固定配置环境（或同一真车赛道）内做抓地 vs 漂移对照。

## 局限与风险

- **版本碎片化严重：** 部分经典论文仓长期未跟随 Ubuntu 22.04/24.04、ROS 2 或最新版 CARLA 升级（如 `drift_drl` 仍停留在 CARLA 0.9.5 时期），工业复用时应借鉴其状态/奖励结构而非强绑旧运行库。
- **从纯仿真漂移到真机仍缺少标准执行器力矩对齐：** 大多数轻量仿真默认前轮转向角速度与电机扭矩响应理想，真实 1:10 RC 舵机或全尺寸 ADAS EPS（~30 Nm 上限）在连续反打切换时会成为第一物理瓶颈。

## 关联页面

- [AI 竞速赛车纵深路线（depth-car-racing）](../../roadmap/depth-car-racing.md) — Stage 0–6 全景导航
- [自主赛车竞速（任务页）](../tasks/autonomous-car-racing.md) · [自主漂移控制](../concepts/autonomous-drifting-control.md) · [抓地竞速 vs 漂移控制](../comparisons/grip-racing-vs-drifting-control.md)

- [强化学习](../methods/reinforcement-learning.md) — 通用 RL 范式；本页是其 **轮式极限驾驶** 垂直切片
- [MPC](../methods/model-predictive-control.md) — LMPC/NMPC 理论基础
- [Sim2Real](../concepts/sim2real.md) — Gym-Khana、xcar-rlgpu、drift-mpc-ackermann 均强调域随机或摩擦自适应
- [仿真平台十年地图](../overview/sim-platforms-decade-technology-map.md) — CARLA 在 AD 基础设施中的位置
- [open-source-games](../entities/open-source-games.md) — GitHub **品类化**开源游戏索引（Racing 节含 STK、TORCS 等）；本页 10 仓之外的横向发现

## 参考来源

- [赛车漂移 RL 开源景观（策展）](../../sources/papers/racing_drift_rl_open_source_landscape.md)
- 各仓库归档见 `sources/repos/` 对应文件

## 推荐继续阅读

- [F1TENTH Gym 文档](https://f1tenth-gym.readthedocs.io)
- [drift_drl 论文](https://arxiv.org/abs/2001.01377)（ICRA 2020）
- [BARC Wiki](https://github.com/MPC-Berkeley/barc/wiki)
- [open-source-games Racing games 节](https://github.com/bobeff/open-source-games#racing-games)
