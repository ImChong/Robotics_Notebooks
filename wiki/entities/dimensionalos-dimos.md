---
type: entity
tags: [framework, open-source, agent, navigation, unitree, quadruped, humanoid, mcp, middleware]
status: complete
updated: 2026-12-10
original: ../../sources/repos/dimensionalos_dimos.md
related:
  - ../concepts/ros2-basics.md
  - ../concepts/model-context-protocol.md
  - ../comparisons/ros2-vs-lcm.md
  - ./unitree-g1.md
  - ./unitree.md
  - ./lerobot.md
  - ./navigation2.md
  - ../overview/navigation-slam-autonomy-stack.md
  - ../tasks/teleoperation.md
  - ./dimensional-can-jev-nav-benchmark.md
  - ./typesafe-jev.md
  - ./paper-navjev-efficient-vln-jev.md
sources:
  - ../../sources/repos/dimensionalos_dimos.md
  - ../../sources/sites/modelcontextprotocol-io.md
  - ../../sources/sites/dimensional_research_can_jev_nav.md
summary: "DimOS（Dimensional）是 agent-native 的物理空间操作系统：Python Module + Blueprint 编排感知/导航/空间记忆/控制，默认无需 ROS，经 LCM 等传输对接 Unitree Go2/G1、机械臂与无人机，并内置 MCP 自然语言 agent 控制。"
---

# DimOS（Dimensional 物理空间 Agent OS）

> **勿与 ICCV 2023 [DIMOS](./paper-dimos-human-scene-motion-synthesis.md)**（室内 SMPL 人–场景运动合成，[zkf1997/DIMOS](https://github.com/zkf1997/DIMOS)）混淆。本文档指 **[dimensionalOS/dimos](https://github.com/dimensionalOS/dimos)** 开源机器人集成栈。

## 一句话定义

**DimOS** 是 Dimensional 推出的 **agent-native 物理空间操作系统**：用 **Python Module + Blueprint** 把相机/LiDAR 感知、SLAM 导航、时空记忆、控制环与 **LLM Agent（MCP skills）** 串成可复用应用；**默认无需 ROS**，一条 `dimos run` 即可在 **Unitree Go2/G1**、机械臂、无人机等硬件或 MuJoCo 仿真上跑通「导航 + agent 对话控制」闭环。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| DimOS | Dimensional Operating System | 本仓库品牌名；README 亦写作 Dimensional |
| MCP | Model Context Protocol | Agent 调用机器人 skills/tools 的开放协议 |
| LCM | Lightweight Communications and Marshalling | DimOS 默认模块间传输；低延迟 pub/sub |
| SLAM | Simultaneous Localization and Mapping | 同步定位与建图，Go2 导航蓝图核心 |
| VLM | Vision-Language Model | 感知栈中的视觉–语言模型推理 |
| ROS 2 | Robot Operating System 2 | 可选传输后端之一，非安装前提 |
| MuJoCo | Multi-Joint dynamics with Contact | `--simulation` 人形/四足仿真后端 |

## 为什么重要

- **降低「先学 ROS 再写机器人」门槛：** README 明确 **no ROS required**；用 `uv pip install 'dimos[base,unitree]'` 即可从回放/仿真起步，对只想快速验证 **导航 + LLM agent** 的团队更友好。
- **Agent-native 一等公民：** CLI 提供 `dimos agent-send`、`dimos mcp list-tools/call`；Blueprint 可原生接入 `McpServer` / `McpClient`，把「hey Robot, go find the kitchen」类指令落到 skills（如 `relative_move`）。
- **跨形态硬件目录：** 同一框架覆盖 **四足（Go2 stable、B1 experimental）**、**人形 G1（beta）**、**xArm / AgileX Piper**、**MAVLink / DJI 无人机（alpha）**，适合作为 **Unitree 生态的 ROS-optional 集成层** 对照 [unitree_ros](./unitree-ros.md) 遗产栈。
- **空间记忆与导航并重：** 除 SLAM + A* 导航外，强调 **spatio-temporal RAG**、动态记忆与物体持久性——把「会走的机器人」推进到「记得环境的 agent」。

## 核心原理与结构

| 组件 | 作用 |
|------|------|
| **Module** | 子系统抽象；类型化 `In[T]` / `Out[T]` 数据流 + `@rpc` 启停；消息对齐 `sensor_msgs.Image`、`geometry_msgs.Twist` 等 |
| **Blueprint** | `autoconnect(module_a(), module_b(), ...)` 按流名与类型自动接线；`.transports({...})` 切换 LCM / SHM / DDS / ROS 2 |
| **Runfile / CLI** | `dimos run <name>`、`--simulation`、`--replay`；`--daemon` + `dimos status/log/stop` 管理长驻进程 |
| **Platform adapters** | `dimos.robot.unitree.go2` / `g1` 连接模块；真机 Go2 经 WebRTC + `ROBOT_IP` |
| **Agents** | MCP server/client 模块；可接 Ollama 本地 LLM（`unitree-go2-agentic-ollama`） |
| **Capabilities** | 导航建图、感知（检测/VLM/音频）、操作（manipulation extra）、空间记忆、可视化（Rerun 等） |

### Navigation 能力（Go2 与 Habitat）

仓库 [Navigation 文档](https://github.com/dimensionalOS/dimos/blob/main/docs/capabilities/navigation/index.md) 与 [Deep Dive](https://github.com/dimensionalOS/dimos/blob/main/docs/capabilities/navigation/deep_dive.md) 描述 **无 ROS** 的 Go2 栈：**column-carving 体素图** → **CostMapper** → **ReplanningAStarPlanner** → `Twist`；蓝图 `unitree-go2`（live mapping）与 `unitree-go2-relocalization`（premap）。无真机时可跑 **`habitat-nav`** 仿真蓝图。

| 工作流 | Blueprint | 要点 |
|--------|-----------|------|
| Live mapping | `unitree-go2` | LiDAR 列雕刻、动态代价图、A* 重规划 |
| Premap | `unitree-go2-relocalization` | 离线 PGO 导出 premap 后重定位 |
| Habitat 评测 | `habitat-nav` | 与 [Can Jev Nav?](./dimensional-can-jev-nav-benchmark.md) / `dimos.evals.suites.habitat_nav` 同系 |

**Nav Arena / Dimcode：** Dimensional 报告 [Can Jev Nav?](https://research.dimensional.org/system-one-navigation) 在 **dimOS + Habitat** 上对比 **Dimcode 导航 tool**、**TypeSafe Jev（2 Hz）** 与 **Pi coding agent**；复现见分支 `feat/typesafe-world-state` 与 [基准实体页](./dimensional-can-jev-nav-benchmark.md)。

## 流程总览（Agentic 四足蓝图）

```mermaid
flowchart LR
  subgraph hw [硬件 / 仿真]
    R[Go2 / G1 Connection Module]
    S[传感器流\ncolor_image / lidar]
  end
  subgraph stack [DimOS 能力]
    P[Perception\n检测 / VLM]
    N[Navigation\nSLAM / costmap / A*]
    M[Spatial Memory\n时空 RAG]
  end
  subgraph agent [Agent 层]
    MS[McpServer\nskills 注册]
    MC[McpClient\nLLM 推理]
  end
  subgraph transport [传输]
    LCM[LCM / SHM / ROS2\n可切换 Transport]
  end
  R --> S
  S --> LCM
  LCM --> P
  LCM --> N
  LCM --> M
  P --> MC
  N --> MC
  M --> MC
  MC --> MS
  MS --> R
```

## 源码运行时序图

以下时序基于本页对应的 [`dimensionalOS/dimos`](https://github.com/dimensionalOS/dimos) 仓库 `main` 分支（而非 ICCV 2023 的 `zkf1997/DIMOS`）：

```mermaid
sequenceDiagram
    autonumber
    actor User as 开发者 / Agent CLI
    participant CLI as dimos.cli.entry:main<br/>lifecycle.py:run
    participant BP as Blueprint.autoconnect<br/>unitree_go2 / solidify
    participant Daemon as dimos.core.daemon<br/>run_coordinator
    participant Coord as ModuleCoordinator<br/>watchdog + RPC
    participant Mods as Robot / Nav / Memory<br/>LCM / SHM / ROS2 流
    participant MCP as McpServer<br/>mcp.py (agent-send / mcp)

    User->>CLI: 执行 dimos run <blueprint>（可选 --simulation / --replay / --daemon）
    CLI->>CLI: BlueprintConfigParser 解析全局配置与参数
    CLI->>BP: autoconnect(...).solidify(choices) 装配模块并检查依赖
    CLI->>Daemon: 调用 run_coordinator(blueprint, parsed_config)
    Daemon->>Coord: spawn_watchdog + ModuleCoordinator.build()
    Coord->>Mods: 拉起各 Module worker 并建立 In/Out 传输流
    Coord->>Coord: health_check() + start_rpc_service()
    Coord->>Mods: coordinator.loop() 持续调度感知、CostMapper 与 A* 规划
    User->>MCP: dimos agent-send / dimos mcp（经 McpAdapter）
    MCP->>Coord: 通过 RPC / capability skills 调用模块动作
```

- **最短复现路径：** 由 `pyproject.toml` 定义的 `dimos` 入口进入 `dimos/cli/entry.py` → `dimos/cli/dimos.py` → `dimos/cli/commands/lifecycle.py:run`，将所选蓝图（如 `dimos/robot/unitree/go2/blueprints/smart/unitree_go2.py` 中的 `unitree_go2`）固化后交给 `ModuleCoordinator` 管理进程、传输与 MCP skills。
- **本次核查源码文件（`dimensionalOS/dimos` `main`）：** `pyproject.toml`、`dimos/cli/entry.py`、`dimos/cli/dimos.py`、`dimos/cli/commands/lifecycle.py`、`dimos/cli/commands/mcp.py`、`dimos/core/daemon.py`、`dimos/core/coordination/blueprints.py`、`dimos/agents/mcp/mcp_server.py`、`dimos/robot/unitree/go2/blueprints/smart/unitree_go2.py`。

## 工程实践

- 安装可选 extras 后通过 `dimos run <blueprint>` 启动蓝图，硬件缺席时先加 `--simulation` 或 `--replay` 在仿真/回放中验证数据流，真机测试需保留急停与限速保护。
- 通过 `dimos mcp list-tools` 与 `dimos agent-send` 调试自然语言技能到 `Twist` 指令的调用链。

## 局限与风险

- **≠ ICCV DIMOS：** 图形学 **human-scene interaction 运动合成** 论文实现是另一项目；检索「DIMOS」时需看组织名 **dimensionalOS** vs **zkf1997**。
- **Pre-Release Beta：** API、硬件成熟度矩阵（🟩/🟨/🟧/🟥）仍在快速迭代；G1/B1/无人机等多为 beta 以下。
- **不是 VLA 训练框架：** 与 [LeRobot](./lerobot.md) 等 **数据集 + 策略训练** 栈正交；DimOS 侧重 **现场集成、导航、agent 编排与 MCP 部署**。
- **ROS 可选而非对立：** 导航能力文档写明可走 **DimOS native 或 ROS**；重度 Nav2/slam_toolbox 生态用户仍可能混用 ROS 2 传输。
- **真机安全：** 自然语言 agent 直接驱动运动前，应沿用 teleop 同款 **急停、限速与仿真预演**（`--simulation` / `--replay`）。

## 关联页面

- [机器人操作](../tasks/manipulation.md) — 延伸阅读，理解操作任务与工具接口。
- [ROS 2 基础](../concepts/ros2-basics.md) — DimOS 宣称无需 ROS 即可起步；ROS 2 仍可作为传输与导航互操作层
- [Model Context Protocol（MCP）](../concepts/model-context-protocol.md) — skills 暴露为 MCP Tools 的协议层
- [ROS 2 vs LCM](../comparisons/ros2-vs-lcm.md) — DimOS 默认 **LCMTransport** 连模块流
- [Unitree G1](./unitree-g1.md) — `dimos --simulation run unitree-g1-sim`；README 列 beta 支持
- [Unitree 品牌](./unitree.md) — Go2/G1 官方 SDK 之外的集成路线
- [LeRobot](./lerobot.md) — 训练/数据侧框架；与 DimOS 部署侧分工
- [Navigation2](./navigation2.md) — ROS 2 导航参考实现；DimOS 提供并行 native 导航路径
- [导航·SLAM·自动驾驶栈总览](../overview/navigation-slam-autonomy-stack.md) — 本栈作为 ROS-optional agent 导航补充
- [Teleoperation](../tasks/teleoperation.md) — 键盘遥操作 xArm7 等 manipulation 演示
- [Can Jev Nav?（Nav Arena）](./dimensional-can-jev-nav-benchmark.md) — dimOS 上 Jev vs Dimcode vs Pi agent 导航基准
- [Jev（TypeSafe）](./typesafe-jev.md) — Nav Arena 与 [NavJev](./paper-navjev-efficient-vln-jev.md) 的 System One 决策面
- [MOSS 垃圾拾取机器人](./moss.md) — dimOS 被列为 MOSS 实机的软件栈；其自主拾取仍在开发中

## 参考来源

- [DimOS 仓库归档](../../sources/repos/dimensionalos_dimos.md)
- [Can Jev Nav? 站点归档](../../sources/sites/dimensional_research_can_jev_nav.md)
- [dimensionalOS/dimos（GitHub）](https://github.com/dimensionalOS/dimos)
- [Dimensional 官网](https://dimensionalos.com/)
- [MCP 官方文档归档](../../sources/sites/modelcontextprotocol-io.md)

## 推荐继续阅读

- [RIO（Robot I/O）](./robot-io-rio.md) — 另一套跨形态 **实时 I/O + 异步 VLA 推理** 编排框架（CMU RSS 2026 线）
- [unitree_ros（ROS1/Gazebo）](./unitree-ros.md) — Unitree 经典 ROS 遗产栈，与 DimOS 选型对照
- DimOS 文档：[Modules](https://github.com/dimensionalOS/dimos/blob/main/docs/usage/modules.md)、[Blueprints](https://github.com/dimensionalOS/dimos/blob/main/docs/usage/blueprints.md)、[CLI](https://github.com/dimensionalOS/dimos/blob/main/docs/usage/cli.md)、[Navigation](https://github.com/dimensionalOS/dimos/blob/main/docs/capabilities/navigation/index.md)（以仓库 `main` 为准）
