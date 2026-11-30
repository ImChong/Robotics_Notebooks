---

type: entity
tags: [entity, simulator, autonomous-driving, carla, urban, sensor-simulation, microsoft, curated-index, awesome-sim2real, awesome-world-action-models-rcl]
status: complete
arxiv: "1711.03938"
updated: 2026-11-30
related:
  - ../tasks/autonomous-car-racing.md
  - ../overview/racing-drift-rl-open-source-landscape.md
  - ./unreal-engine-5.md
  - ./airsim.md
  - ./drift-drl.md
  - ../concepts/sim2real.md
  - ../overview/sim-platforms-decade-technology-map.md
  - ../entities/awesome-sim2real.md
  - ../overview/lc-awesome-sim2real-technology-map.md
  - ../methods/reinforcement-learning.md
  - ../tasks/locomotion.md
  - ../tasks/manipulation.md
  - paper-rcl-wam-robot-learning-control-survey.md
  - ../overview/rcl-awesome-wam-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/vla.md
  - ../../roadmap/depth-car-racing.md
sources:
  - ../../sources/papers/carla_arxiv_1711_03938.md
  - ../../sources/blogs/wechat_shenlan_sim_platforms_top8_decade.md
  - ../../sources/repos/carla.md
  - ../../sources/papers/racing_drift_rl_open_source_landscape.md
  - ../../sources/papers/lc_awesome_sim2real_1711_03938_carla-an-open-urban-driving-simulator.md
  - ../../sources/papers/lc_awesome_sim2real_catalog.md
  - ../../sources/repos/awesome-sim2real.md
  - ../../sources/papers/rcl_awesome_wam_ref_75baf2ba00d451202231_carla-an-open-urban-driving-simulator.md
  - ../../sources/papers/rcl_awesome_wam_catalog.md
  - ../../sources/repos/awesome-world-action-models-rcl.md
original:
  - ../../sources/papers/carla_arxiv_1711_03938.md
summary: "面向自动驾驶的开源城市仿真平台：Unreal Engine 驱动的高保真城市场景、多传感器套件与交通参与者，是 AD 感知–规划–控制闭环与 Sim2Real 研究的经典基础设施；亦是多条 CARLA 系漂移 RL 研究的仿真宿主。"
---

# CARLA

**CARLA**（Car Learning to Act）是面向 **自动驾驶** 研究的开源 **城市驾驶仿真器**，以 Unreal Engine 提供高保真视觉与物理交互环境。

## 一句话定义

> CARLA 为自动驾驶提供 **可编程城市沙盒**：动态交通、多相机/激光雷达传感器与可重复场景，让感知、预测、规划算法在仿真中安全迭代后再上路。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| AD | Autonomous Driving | 自动驾驶 |
| LiDAR | Light Detection and Ranging | 激光雷达 |
| Sim2Real | Simulation to Real | 仿真到真实部署迁移 |
| API | Application Programming Interface | 仿真控制与传感器接口 |

## 为什么重要

虽非人形具身主线，CARLA 在 **移动机器人 Sim2Real** 方法论上影响深远：

1. **传感器丰富**：RGB、深度、语义分割、LiDAR、IMU 等标准套件。
2. **交通生态**：NPC 车辆/行人、天气与光照随机化，支撑 **域随机化** 研究。
3. **社区基准**：大量 AD 数据集与 leaderboard 以 CARLA 为后端或对照。

深蓝具身智能 [十年盘点](../../sources/blogs/wechat_shenlan_sim_platforms_top8_decade.md) 在文尾将其与具身平台并列，强调 **各垂直方向的基础设施价值**。

## 核心原理

- **UE4/UE5 服务器–客户端解耦（LibCarla）：** 服务端负责 UE 场景渲染与 PhysX 物理步进；Python 客户端通过同步 `world.tick()` 或异步回调接收 RGB/语义/深度/LiDAR 数据并下发 `[throttle, steer, brake]` 控制命令。
- **PhysicsControl 可调极限动力学：** 暴露单轮摩擦曲线、质心偏移、发动机扭矩曲线与悬挂参数，使 [drift_drl](./drift-drl.md) 等项目能够在弯道中激发大侧偏角可控漂移（详见 [CoRL 2017 原论文归档](../../sources/papers/carla_arxiv_1711_03938.md) 与 [AI 竞速赛车纵深路线](../../roadmap/depth-car-racing.md)）。
- **Scenario Runner：** 可复现多交通参与者对抗、18 档天气预设与极端切入场景脚本。

## 工程实践

- **漂移/竞速研究务必开启同步模式 + 固定仿真步长：** 在 `apply_settings()` 中打开 `synchronous_mode = True` 与固定 `fixed_delta_seconds`（如 `0.02 s` / `0.05 s`），否则客户端感知帧与 PhysX 步进错拍会直接破坏 RL 马尔可夫性。
- **按需求切换无视觉/有视觉实验：** 做纯状态竞速/漂移算法消融优先在 [F1TENTH Gym](./f1tenth-gym.md) 或 [xcar-rlgpu](./xcar-rlgpu.md) 跑通，再把已收敛构型迁回 CARLA 测试强光、天气与动态 NPC 避撞（并核对 custom build 依赖版本，如 `drift_drl` 锁定 0.9.5）。

## 常见误区或局限

- **误区：CARLA = 人形仿真** — 本体是 **轮式车辆**；足式/人形见 [Isaac Lab](./isaac-lab.md)、[MuJoCo](./mujoco.md)。
- **局限：操作与室内** — 室内交互见 [AI2-THOR](./ai2-thor.md)、[Habitat](./habitat-sim.md)。
- **漂移复现陷阱：** [drift_drl](./drift-drl.md) 等研究常锁定 **旧版定制 CARLA build**，与当前主线 release 不直接互换——选型见 [赛车漂移 RL 开源景观](../overview/racing-drift-rl-open-source-landscape.md)。

## 源码运行时序图

入口：服务端 `./CarlaUnreal.sh`（见 `Docs/start_quickstart.md`），客户端 `python3 generate_traffic.py`（`PythonAPI/examples/generate_traffic.py`）

```mermaid
sequenceDiagram
    participant P as Python 客户端<br/>generate_traffic.py
    participant L as LibCarla 客户端<br/>detail/Simulator
    participant S as Unreal 侧 RPC 服务<br/>Server/CarlaServer.cpp
    participant G as 游戏线程<br/>Game/CarlaEngine.cpp
    participant E as 当前 Episode<br/>Game/CarlaEpisode.cpp

    Note over G,E: 服务端进程由 CarlaUnreal.sh 启动，FCarlaEngine 驱动 UE 世界
    P->>L: carla.Client(host, port)、set_timeout、get_world()
    L->>S: RPC 请求（各 BIND_SYNC / BIND_ASYNC 处理函数）
    P->>L: apply_batch_sync(SpawnActor 与 SetAutopilot 命令)
    L->>S: apply_batch（BIND_SYNC，逐条执行 Command）
    S->>E: 生成 Actor（spawn_actor 处理函数调用 SpawnActorWithInfo）
    E-->>S: 序列化后的 Actor 句柄
    S-->>L: 批量命令结果
    L-->>P: 返回 actor id 列表

    loop 每个仿真帧（同步模式，world.tick）
        P->>L: world.tick() → Simulator::Tick
        L->>L: NavigationTick（行人导航）
        L->>S: SendTickCue（RPC tick_cue）
        S-->>S: TickCuesReceived 加一，返回下一帧号
        G->>S: OnPreTick 中 Server.RunSome(1) 直到 TickCueReceived
        G->>E: UpdateFrameCounter，TickTimers(DeltaSeconds)
        Note over G: UE 世界推进一帧（物理与渲染）
        G->>E: OnPostTick → WorldObserver.BroadcastTick，传感器 PostPhysTick
        L->>L: SynchronizeFrame 等待该帧的 Episode 快照
        L-->>P: 返回帧号
    end
```

图依据：carla-simulator/carla@a3c6d7f，读过 `Docs/start_quickstart.md`、`PythonAPI/examples/generate_traffic.py`、`LibCarla/source/carla/client/detail/Simulator.cpp`（`Tick`、`WaitForTick`）、`LibCarla/source/carla/client/Client.h`、`Unreal/CarlaUnreal/Plugins/Carla/Source/Carla/Server/CarlaServer.cpp`（`BindActions`、`tick_cue`、`spawn_actor`、`apply_batch`）、`Unreal/CarlaUnreal/Plugins/Carla/Source/Carla/Game/CarlaEngine.cpp`（`OnPreTick`、`OnPostTick`）、`Unreal/CarlaUnreal/Plugins/Carla/Source/Carla/Game/CarlaEpisode.cpp`（`SpawnActorWithInfo`）；`apply_batch` 内部分派未逐行核对。

## 关联页面

- [AirSim](./airsim.md) — 另一 UE 系机器人视觉仿真
- [drift_drl](./drift-drl.md) — CARLA 0.9.5 高速漂移 DRL 经典基线
- [赛车漂移 RL 开源景观](../overview/racing-drift-rl-open-source-landscape.md)
- [Sim2Real](../concepts/sim2real.md)
- [十年仿真平台技术地图](../overview/sim-platforms-decade-technology-map.md)
- [目标检测（Object Detection）](../methods/object-detection.md) — 多相机与交通参与者提供驾驶感知场景，检测精度不等于驾驶成功率。
- [Reinforcement Learning (RL, 强化学习)](../methods/reinforcement-learning.md) — 漂移等学习控制实验以仿真交互产生训练数据，须锁定车辆与场景配置。

## 参考来源

- [sources/blogs/wechat_shenlan_sim_platforms_top8_decade.md](../../sources/blogs/wechat_shenlan_sim_platforms_top8_decade.md)
- [sources/repos/carla.md](../../sources/repos/carla.md)
- Dosovitskiy et al., *CARLA: An Open Urban Driving Simulator* — [arXiv](https://arxiv.org/abs/1711.03938)
- [`sources/papers/lc_awesome_sim2real_1711_03938_carla-an-open-urban-driving-simulator.md`](../../sources/papers/lc_awesome_sim2real_1711_03938_carla-an-open-urban-driving-simulator.md) — 本条目策展摘录
- [`sources/papers/lc_awesome_sim2real_catalog.md`](../../sources/papers/lc_awesome_sim2real_catalog.md) — 列表总表
- [`sources/repos/awesome-sim2real.md`](../../sources/repos/awesome-sim2real.md)
- [`sources/papers/rcl_awesome_wam_ref_75baf2ba00d451202231_carla-an-open-urban-driving-simulator.md`](../../sources/papers/rcl_awesome_wam_ref_75baf2ba00d451202231_carla-an-open-urban-driving-simulator.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 源码核对（2026-11-02）：carla-simulator/carla@a3c6d7f，读过 Docs/start_quickstart.md、PythonAPI/examples/generate_traffic.py、LibCarla/source/carla/client/detail/Simulator.cpp、LibCarla/source/carla/client/Client.h、Unreal/CarlaUnreal/Plugins/Carla/Source/Carla/Server/CarlaServer.cpp、Unreal/CarlaUnreal/Plugins/Carla/Source/Carla/Game/CarlaEngine.cpp、Unreal/CarlaUnreal/Plugins/Carla/Source/Carla/Game/CarlaEpisode.cpp；时序图依据以上文件，未运行代码。

## 推荐继续阅读

- [CARLA 官方文档](https://carla.org/)
- [仿真器选型指南](../queries/simulator-selection-guide.md)
