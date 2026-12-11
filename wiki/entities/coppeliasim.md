---
type: entity
tags: [sim2real, tooling, deployment, hmi-opensource-table, repo]
status: complete
updated: 2026-12-12
project_id: coppeliasim
code: https://github.com/CoppeliaRobotics/coppeliaSimLib
repository_owner: CoppeliaRobotics
original:
  - ../../sources/repos/coppeliasim.md
summary: "CoppeliaSim：通过场景对象脚本、远程API和多物理后端组织机器人任务，能够快速组合机械臂、传感器与交互物体；其可编程场景层是RLBench等多任务操作环境的基础，也便于做流程型原型。"
related:
  - ../concepts/sim2real.md
  - ../entities/isaac-lab.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/hmi-opensource-projects-coverage.md
sources:
  - ../../sources/repos/coppeliasim.md
  - ../../sources/repos/humanoid-motion-intelligence.md
---

# CoppeliaSim

[CoppeliaSim](https://github.com/CoppeliaRobotics/coppeliaSimLib) 收录于具身智能研究室 [开源项目主表](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E5%BC%80%E6%BA%90%E9%A1%B9%E7%9B%AE%E4%B8%BB%E8%A1%A8.md) 的「工程与实机部署」分组，是本库为该入口建立的独立详情节点。

## 一句话定义

通过场景对象脚本、远程API和多物理后端组织机器人任务，能够快速组合机械臂、传感器与交互物体；其可编程场景层是RLBench等多任务操作环境的基础，也便于做流程型原型。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 仿真到真机部署主线 |
| RL | Reinforcement Learning | 训练与评测常用框架 |
| API | Application Programming Interface | 仿真/中间件编程接口 |
| SDK | Software Development Kit | 真机与工具链开发套件 |

## 为什么重要

- **主表工程定位清晰**：该条目被放在「工程与实机部署」下，说明它服务的是这条人形运动智能问题链上的具体环节，而不是泛泛的链接收藏。
- **可对照开源边界**：主表已概括其可复现范围（训练/推理/部署或仅方法页）；选型时应先读本页「开源状态」，再回官方 README / 项目页核对许可证与平台支持。
- **便于知识库交叉引用**：独立节点让路线图、对比页与 ingest 日志可以稳定链接，避免只在策展列表里「点名」却无法下钻。

## 核心原理

宿主 C API 管理场景生命周期。运行态通过主循环执行适用的脚本逻辑并推进固定仿真步；外部同步步进需要单独启用与触发。

```mermaid
flowchart LR
    A[加载场景与模型] --> B[初始化核心库和脚本]
    B --> C[仿真循环]
    C --> D[处理场景与碰撞接触]
    D --> E[产出仿真状态和观测]
    E --> C
```

## 源码运行时序图

`CoppeliaRobotics/coppeliaSimLib` 在 `CMakeLists.txt` 中构建为共享库 `coppeliaSim`，由宿主可执行程序通过 `sourceCode/interfaces/sim.cpp` 暴露的 C API 驱动初始化、主循环与仿真步进：

```mermaid
sequenceDiagram
    autonumber
    actor Host as 宿主进程 / 客户端
    participant API as sim.cpp / simInternal.cpp
    participant App as App (app.cpp)
    participant Thr as CSimThread (simThread.cpp)
    participant SC as CSceneContainer (sceneContainer.cpp)
    participant Sim as CSimulation (simulation.cpp)

    Host->>API: simInitialize(appDir, options)
    API->>App: simInitialize_internal() -> App::init()
    App->>SC: new CSceneContainer() + initialize()
    App->>SC: 加载插件/Add-On 并触发 sim_syscb_init
    Host->>API: simStartSimulation()
    API->>Sim: simStartSimulation_internal() -> startOrResumeSimulation()
    Sim->>SC: simulationAboutToStart() + setSimulationState(sim_simulation_running)
    loop 主事件循环
        Host->>API: simLoop(callback, options)
        API->>App: simLoop_internal() -> App::loop()
        App->>SC: instancePass() + dispatchEvents()
        App->>API: 轮询 simGetSimulatorMessage 处理启停/暂停请求
        alt 宿主允许步进且仿真推进中
            App->>SC: 满足步进条件时运行可用的主脚本
            App->>Sim: 主脚本未挂起等条件满足时推进一步
            Sim->>SC: simulationAboutToStep() 推进仿真时间步
        end
        App->>Thr: appendSimulationThreadCommand / _handleSimulationThreadCommands()
    end
    Host->>API: simDeinitialize()
    API->>App: simDeinitialize_internal() -> App::cleanup()
```

核对源码路径（`CoppeliaRobotics/coppeliaSimLib` 固定提交 `d9136e0d`）：`CMakeLists.txt`、`sourceCode/interfaces/sim.cpp`、`sourceCode/interfaces/simInternal.cpp`、`sourceCode/various/app.cpp`、`sourceCode/various/simThread.cpp`、`sourceCode/mainContainers/sceneContainer.cpp`、`sourceCode/mainContainers/scene.cpp`、`sourceCode/mainContainers/sceneContainers/simulation.cpp`。

## 工程实践

锁定场景、仿真步长和动力学引擎，按任务记录观察/动作的相位。外部客户端需与仿真逐帧同步时按官方 stepping mode 使用，不要拿已调用远程接口或 UI 帧率推断场景推进了多少步。

## 局限与风险

核心库的许可不等于完整安装包、附带模型和插件皆同一许可。远程锁步、物理后端及脚本行为各自验证；可视化动作并不说明可把同样的控制指令下发真机。

## 关联页面

- [工程仿真流程](../methods/engineering-simulation-workflow.md)：分开配置模型、实验协议与结果。
- [操作任务](../tasks/manipulation.md)：场景与观测组织可以复用，抓取指标与真机验收仍独立。

- [sim2real](../concepts/sim2real.md)
- [isaac-lab](../entities/isaac-lab.md)
- [Humanoid Motion Intelligence](./humanoid-motion-intelligence.md)
- [开源主表覆盖索引](../queries/hmi-opensource-projects-coverage.md)
- [Manipulation](../tasks/manipulation.md) — 可编程机械臂与交互物体场景支撑多任务操作原型。
- [Behavior Cloning（行为克隆）](../methods/behavior-cloning.md) — 若从场景采集示范训练策略，先核对观测、动作和控制频率的一致性。

## 参考来源

- [官方 README 与源码固定版本](https://github.com/CoppeliaRobotics/coppeliaSimLib/tree/d9136e0dd6022344f37640f85d2d0a4b3219e997)。

- [CoppeliaSim 来源归档](../../sources/repos/coppeliasim.md)
- [Humanoid Motion Intelligence 仓库归档](../../sources/repos/humanoid-motion-intelligence.md)
- [开源项目主表（上游）](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E5%BC%80%E6%BA%90%E9%A1%B9%E7%9B%AE%E4%B8%BB%E8%A1%A8.md)

## 推荐继续阅读

- [官方入口](https://github.com/CoppeliaRobotics/coppeliaSimLib)
- [Humanoid Motion Intelligence 知识库实体页](./humanoid-motion-intelligence.md)
