---
type: entity
project_id: robosandbox-api
repository_owner: WondayAI
tags: [simulation, benchmark, robot-software]
status: complete
updated: 2026-12-16
project: https://github.com/WondayAI/RoboSandbox_API
code: https://github.com/WondayAI/RoboSandbox_API
original: ../../sources/repos/robosandbox-api.md
sources:
  - ../../sources/repos/robosandbox-api.md
related:
  - ../methods/robot-simulation-integration.md
  - ../methods/robot-software-integration.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
  - ../entities/robodojo.md
  - ../entities/robotwin.md
summary: "WondayAI 的 Apache-2.0 Python SDK，通过同一会话接口接入本地环境、WebSocket RPC 或 Docker；提供 RoboDojo、RoboTwin 适配器和 WonderSim 录制动作回放。"
---

# RoboSandbox_API：机器人策略的仿真与评测接口 | RoboSandbox_API: A Robot Policy Interface for Simulation and Evaluation

## 一句话定义

**RoboSandbox_API** 是 WondayAI 于北京时间 2026-12-16 发布的开源 Python 接口层。策略用同一套会话方法获取观测、发送动作和读取评分；适配器负责把这些调用翻译成各仿真器的操作。

## 英文缩写速查

| 缩写 | 英文全称 | 在项目中的含义 |
| --- | --- | --- |
| API | Application Programming Interface | 策略与环境之间的调用约定 |
| RPC | Remote Procedure Call | 通过 WebSocket 调用运行在另一进程或主机上的环境 |
| EE | End Effector | 末端执行器；在 `ee` 模式用末端位姿和夹爪指令控制 |
| RL | Reinforcement Learning | 可使用同一环境接口收集交互轨迹和奖励 |

## 为什么重要

评测脚本不必随仿真器重写会话循环。尤其在策略端和仿真端依赖不兼容时，二者可以用 RPC 分开部署。**统一的是调用方式，不是机器人动作语义、坐标系或不同基准的评分。**

## 核心机制

- `open_source` 在当前 Python 进程运行适配器；`connect_rpc` 连接已有服务；`open_docker` 启动兼容镜像，再通过 RPC 连接。远程两端须支持协议 2.0。
- `describe_task` 检查动作与观测约定，`create_session` 分配任务槽位，`reset` 开始一回合。策略按槽位发送动作字典，`step` 返回下一批观测和结束标志。`score` 可读取当前分数后继续；`finish` 结算回合；`close_session` 释放会话。
- 观测分为 `state` 和 `vision`；具体字段、单位、参考系及传感器能力以任务定义为准。两个适配器文档都用 `xyz_wxyz` 表示末端位姿，但 RoboTwin 用世界系，RoboDojo 用各并行环境自己的原点。
- RoboDojo 基于 Isaac Sim / PhysX，适配器可以并行运行同一任务并统一重置，文档默认上限 10 槽。RoboTwin 基于 SAPIEN，每实例一个任务与一个槽位，支持关节和末端两类动作。

```mermaid
flowchart LR
  P["策略或录制动作"] --> A["SandboxEnv：观测、动作、评分"]
  A --> S["本地 Python"]
  A --> R["WebSocket RPC"]
  A --> D["Docker 启动后走 RPC"]
  S --> E["适配器执行任务"]
  R --> E
  D --> E
  E --> O["仿真器返回观测、结束标志与得分"]
  O --> P
```

## 工程实践

固定版本的 CPU 滑块例子已实跑：移动策略三步到 3 cm，得分 1.0；保持不动五步，得分 0.0。
先用仓库的 CPU 滑块例子检查接口接通，再选 RoboTwin 的 `beat_block_hammer` 测单槽位，或 RoboDojo 的 `align_blocks` 测同任务多槽位。前者和后者仍要另装仿真运行时及资产；已有 RPC 服务的客户端不必本地安装仿真器。换后端时先核对相机、动作维数/单位、末端参考系、初始种子和成功条件，再比较得分。

### WonderSim 源码运行时序

```mermaid
sequenceDiagram
  participant C as wondersim.py
  participant A as SandboxEnv RPC
  participant S as WonderSim
  C->>A: health / capabilities / describe_task
  A->>S: 检查任务、机器人和支持的能力
  C->>A: create_session，一槽、EE、force=False
  C->>A: reset，种子 42
  A-->>C: 第一帧观测
  loop 最多 267 步，收到 done 提前停止
    C->>A: step，发送录制动作或自定义策略动作
    A->>S: 应用动作并推进仿真
    A-->>C: 下一观测与 done
  end
  C->>A: finish
  A-->>C: 步数、得分和目标达成标记
  C->>A: finally 中 close_session
```

固定版本中，脚本加载 `sample_211_pi_x5_ee_trace.json`，取 `pi_x5_mobile` 的右臂七维末端位姿与一维夹爪开度。实数统计是 **267 条动作**，代码设为上限而不是保证执行次数。默认按动作表回放；只有传入自定义 `policy(obs)` 才依观测决定下一步。因此它验证的是接口和录制动作的回放路径，不是自主操作成绩。

## 局限与风险

- WonderSim 实际回放需已运行的 RPC 2.0 服务，或兼容镜像、GPU 与对应任务包。本仓提供的是 SDK、适配器和动作记录，不能把它当作完整仿真器或资产发布。
- 截至核对，未在对应 WonderSim、RoboTwin 或 RoboDojo 环境实跑，不报告回放分数。不要直接拿不同基准的数字作横比。

## 关联页面

- [机器人仿真集成](../methods/robot-simulation-integration.md)
- [机器人软件集成](../methods/robot-software-integration.md)
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md) — 统一仿真评测的会话与 RPC 调用契约，同时保持各基准的坐标系、动作语义与评分独立。
- [RoboDojo](robodojo.md)
- [RoboTwin](robotwin.md)

## 参考来源

- [官方仓库、接口文档与源码归档](../../sources/repos/robosandbox-api.md)

## 推荐继续阅读

- 先用官方环境指南核对 `action_schema` 和 `observation_schema`，再按适配器文档接各基准，最后按 WonderSim 文档准备回放所需的服务或容器。
