---
type: entity
tags: [agibot, simulation, benchmark, sim2real, open-source]
status: complete
updated: 2026-12-10
arxiv: "2601.02078"
code: https://github.com/AgibotTech/genie_sim
original:
  - ../../sources/papers/genie_sim_3_arxiv_2601_02078.md
  - ../../sources/repos/genie_sim.md
  - ../../sources/repos/genie_sim_robocoliseum.md
related:
  - ../queries/embodied-eval-benchmark-selection-loop.md
  - ../overview/agibot-june-2026-release-technology-map.md
  - ../overview/agibot-release-category-02-sim-training-eval.md
  - ./robocoliseum.md
  - ./go-2.md
  - ../queries/simulator-selection-guide.md
  - ../overview/robot-training-stack-layers-technology-map.md
  - ./paper-towards-agentic-robots-survey.md
  - ../overview/awesome-agentic-robots-node-index.md
sources:
  - ../../sources/papers/genie_sim_3_arxiv_2601_02078.md
  - ../../sources/blogs/wechat_embodied_ai_lab_agibot_june_2026_release.md
  - ../../sources/repos/genie_sim.md
  - ../../sources/sites/genie_sim.md
  - ../../sources/repos/genie_sim_3.md
  - ../../sources/repos/genie_sim_robocoliseum.md
  - ../../sources/sites/robocoliseum.md
  - ../../sources/repos/awesome-agentic-robots-survey-index.md
summary: "Genie Sim 3.0 是智元开源的仿真训练与评测平台：支持自然语言/图像生成可交互三维场景，提供 Genie Sim Benchmark 五类能力评测，并对接 RLinf、并行仿真与在线微调。"
---

# Genie Sim 3.0

**Genie Sim 3.0** 是智元 [AgibotTech/genie_sim](https://github.com/AgibotTech/genie_sim) 开源的 **高保真综合仿真平台**（入口：<https://agibot-world.com/genie-sim>）。在 [智元 2026-06 发布地图](../overview/agibot-june-2026-release-technology-map.md) 中承担 **仿真训练与评测** 段：把 **场景生成** 接到训练、评测与后训练，以降低真机试错成本。

## 一句话定义

**语言/图像驱动的三维场景生成 + 机器人能力 Benchmark + RL 训练接口**，目标是把仿真价值落到 **减少真机试错** 而非仅做可视化。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 仿真策略迁移真机 |
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略 |
| Gym | OpenAI Gym API | 强化学习标准环境接口惯例 |

## 为什么重要

- **场景生成：** 一句话或一张图生成可漫游、可训练的三维世界，并输出 RGB、深度、激光雷达等多模态数据。
- **Genie Sim Benchmark：** 五类核心能力——指令跟随、空间理解、操作执行、扰动适应、Sim2Real 迁移。
- **RoboColiseum 在线挑战赛：** [RoboColiseum](./robocoliseum.md) 把仿真评测产品化为 **四块独立能力榜**（instruction / spatial / manip / robust）+ **WebSocket 隧道远程推理** + ModelScope **LeRobot v2.1** 训练数据；skill 集成于 genie_sim 开源仓。
- **训练栈：** 支持 RLinf、并行仿真、标准 Gym 接口与 **在线微调**。
- **Sim2Real 叙事（论文 Table I–II）：** 在 4 任务 × 4 数据配置（32 组实验，$\pi_{0.5}$）中，仿真与真机线性相关性达 **$R^2 = 0.931$**（斜率 $\approx 1.023$）；等量（500 eps）合成数据略弱于真机，但放量至 **1500 eps** 后在 8 任务平均达 **0.83（sim-to-real）**，超越 500 eps 真机微调基线（0.75）。Agibot G2 四维基准测试显示 `Instruction`（0.76）/ `Robust` 表现较稳，但相机/位姿扰动与连续整理/空间堆叠（≤0.30）仍是短板。

## 核心原理

依据 [Genie Sim 3.0 论文](../../sources/papers/genie_sim_3_arxiv_2601_02078.md) 与 [官方源码快照](../../sources/repos/genie_sim.md)，平台由「资产与场景构建—双路采集—两条独立仿真运行栈—闭环评测」组成：

```mermaid
flowchart TB
  GEN["Genie Sim Generator\n意图解析 + ChromaDB 5140 资产检索 + DSL 组装 USD"]
  REC["真实环境重建\nMetaCam LiDAR + 3DGS + Difix3D+ + PGSR Mesh"]
  DATA["双路数据生成\nPICO VR 遥操作 / cuRobo+GraspNet 自动采集 (10k+ h)"]
  CLI["geniesim CLI (Docker / 工作区)"]
  BM["geniesim_benchmark\nIsaac / MuJoCo / Newton / libuipc 闭环评测"]
  ROS["geniesim_ros (RT Engine)\nROS 2 实时物理 + MoveIt 2 + ros2_control"]
  EVAL["RoboColiseum 四榜 & RLinf 训练\nInstruction / Spatial / Manip / Robust"]
  GEN & REC --> CLI
  GEN --> DATA --> EVAL
  CLI --> BM --> EVAL
  CLI --> ROS
```

目前先用 `geniesim` CLI 管理容器和工作区，再按目标选择两条**独立的运行栈**：

| 路径 | 用途与边界 |
|------|------------|
| `geniesim_benchmark` | 直接使用 Isaac Sim（或 MuJoCo / Newton / libuipc）运行基准、连接策略推理服务并评分；RoboColiseum 使用同一评测生态。 |
| `geniesim_ros` | ROS 2 实时交互引擎，物理、渲染与机器人共享仿真时间，接入 MoveIt 2、ros2_control、遥操作和记录。 |

官方计划将 benchmark 重构为 `geniesim_ros` 之上的层；截至源码快照仍未合并，场景格式和启动流程不能假设互通。场景生成、世界生成、遥操作和自动采集分别由其他模块承担；`geniesim_world` 输出的 Gaussian/PLY 接入实时引擎仍在计划中。

## 工程实践

- **运行时选择：** `main@a3995e9` 主线默认容器已升级至 **Python 3.12 + Isaac Sim 6.2**（`geniesim docker` / `docker6.2` 对应 `geniesim4:latest`）；旧版 **Isaac Sim 4.5 / 5.1**（Humble / Jazzy 旧容器）已标记为 E.O.L. 废弃，既有 ROS 2 系统集成前应先核对容器镜像与分支兼容。
- **物理后端：** RT Engine 支持 Isaac Sim PhysX、实验性 Isaac Sim Newton 与独立 Newton；官方说明独立 Newton 路径支持布料和软体，后端能力不可混同。
- **资产与数据接入：** 资产托管于 [Hugging Face GenieSimAssets](https://huggingface.co/datasets/agibot-world/GenieSimAssets) / ModelScope，合成数据见 `GenieSim3.0-Dataset`（LeRobot v2.1 格式），闭环评测采用 `WebSocket + msgpack` 解耦推理服务与仿真端。

## 局限与风险

- **开源与许可边界：** 仓库已公开代码与资产/数据集下载入口，但 `geniesim_*` 和 `data_collection` 默认 MPL 2.0，重建模块含多种许可，商用或二次分发前须逐目录核对。
- **Sim2Real 外推边界：** 官方在四项任务上的仿真与真机对比（Sim2Real 差距 <10%）是在特定任务、数据量和 $\pi_{0.5}$ 模型下的实验结果，不能无条件外推到所有接触丰富任务；长程连续分拣（`Sorting Packages Continuous`）和空间构造类任务在当前基准上仍接近未解（≤0.30）。
- **两套运行栈未统一：** `geniesim_benchmark` 与 `geniesim_ros` 的场景格式、启动方式和资产接口仍各自独立，迁移成本需提前评估。

## 与 GE-Sim 2.0 / GO-2

| 项目 | 分工 |
|------|------|
| GE-Sim 2.0 | **视频世界模型** 闭环 |
| Genie Sim 3.0 | **场景级仿真** 训练与 benchmark |
| GO-2 | 文内在 Genie Sim Benchmark 与 Sim2Real 评测中报告领先结果 |

## 源码运行时序图

入口：`geniesim benchmark run <TASK> --infer-host=127.0.0.1:8999 --benchmark.num_episode=1`（`source/geniesim_benchmark/benchmark_test_docs.md`；先 `geniesim docker5.1 up` 起 `geniesim3` 容器并 `geniesim ros build dev`）。下图只画 Benchmark 评测链路，且取 `runtime=isaac` 分支；同一 CLI 还会按任务配置派发到 `run_mujoco.py`（mujoco）或 `geniesim_benchmark.{newton,libuipc}.runner`，这些分支及 `geniesim_ros` 的 RT Engine、`geniesim_teleop`、`geniesim_scene_agent`、`geniesim_world` 等其它模块未读，不在图中。

```mermaid
sequenceDiagram
    participant CLI as geniesim_cli/commands/benchmark.py
    participant App as geniesim_benchmark/app/app.py (Isaac Sim)
    participant TM as app/task_manager.py (worker 线程)
    participant TB as benchmark/task_benchmark.py (TaskBenchmark)
    participant Env as benchmark/envs (PiEnv 等)
    participant Pol as benchmark/policy/corobotpolicy.py
    participant Srv as 用户推理服务 (WebSocket + msgpack)

    CLI->>CLI: _do_run：_resolve_config(TASK)，_task_runtime 判定运行时
    CLI->>App: os.execvp(python app.py --config ... --benchmark.infer_host=...)
    App->>App: AppLauncher 启动 simulation_app，main() 建 World / UIBuilder / APICore
    App->>TM: TaskManager(api_core, cfg.benchmark).start()
    TM->>TB: worker 线程内 TaskBenchmark(config, api_core).evaluate_policy()
    App->>App: 主线程 while simulation_app.is_running() 循环 step_world；物理回调 api_core.physics_step
    TB->>Pol: create_policy：model_arc==corobot 时建 CoRobotPolicy(host, port)
    TB->>Env: create_env(episode_file, instance_id)
    loop evaluate_episode 每步
        TB->>Pol: act(observation, task_instruction, gen_config)
        alt action_buffer 为空
            Pol->>Srv: infer(payload)：ws.send(msgpack) 并 ws.recv()
            Srv-->>Pol: 动作序列 chunk，写入 action_buffer
        end
        Pol-->>TB: action
        TB->>Env: step(action)
        Env->>App: api_core 下发关节 / 底盘指令
        Env-->>TB: observation, done, task_progress
    end
    TB->>TB: 汇总评测结果（evaluate_summary）
```

图依据：AgibotTech/genie_sim@f2d37a7，读过 README.md、source/geniesim_benchmark/benchmark_test_docs.md、source/geniesim_cli/src/geniesim_cli/commands/benchmark.py（_do_run、_build_app_cmd、_do_check_inference）、source/geniesim_benchmark/src/geniesim_benchmark/app/app.py、app/task_manager.py、benchmark/task_benchmark.py（create_policy、evaluate_episode 片段）、benchmark/policy/corobotpolicy.py（infer、act）、benchmark/envs/pi_env.py（仅 grep 到 api_core 调用，未通读）。

## 关联页面

- [仿真训练与评测分类 hub](../overview/agibot-release-category-02-sim-training-eval.md)
- [Agentic Robots 综述](./paper-towards-agentic-robots-survey.md)
- [Awesome Agentic Robots 独立项目节点导航](../overview/awesome-agentic-robots-node-index.md)
- [训练栈分层地图](../overview/robot-training-stack-layers-technology-map.md)
- [RoboColiseum](./robocoliseum.md) — Genie Sim 在线仿真挑战赛与四榜
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md) — 本页可归入其 ③ / ④ 层：Genie Sim Benchmark 五类能力仿真评测与 sim2real 对接

- [机器人仿真场景生成](../methods/robot-simulation-scene-generation.md)：对照场景、资产与可运行性检查。
- [视觉表征学习](../methods/visual-representation-learning.md)：对照图像特征与下游视觉任务。

## 参考来源

- [Genie Sim 3.0 论文原文归档（arXiv:2601.02078）](../../sources/papers/genie_sim_3_arxiv_2601_02078.md)

- [Genie Sim 3.0 源码归档](../../sources/repos/genie_sim_3.md)（<https://github.com/AgibotTech/genie_sim>）

- [Genie Sim 3.0 源码归档](../../sources/repos/genie_sim.md)（<https://github.com/AgibotTech/genie_sim>）

- [Genie Sim 项目页归档](../../sources/sites/genie_sim.md)

- [wechat_embodied_ai_lab_agibot_june_2026_release.md](../../sources/blogs/wechat_embodied_ai_lab_agibot_june_2026_release.md)
- [Awesome Agentic Robots 快照归档](../../sources/repos/awesome-agentic-robots-survey-index.md)

- 源码核对（2026-11-02）：AgibotTech/genie_sim@f2d37a7，读过 README.md、source/geniesim_benchmark/benchmark_test_docs.md、source/geniesim_cli/src/geniesim_cli/commands/benchmark.py、geniesim_benchmark/app/{app.py,task_manager.py}、benchmark/task_benchmark.py、benchmark/policy/corobotpolicy.py、benchmark/envs/pi_env.py（片段）；时序图依据以上文件，未运行代码。

## 推荐继续阅读

- [机器人论文阅读笔记：Genie Sim 3.0](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/06_Manipulation/Genie_Sim_3.0__A_High-Fidelity_Comprehensive_Simulation_Platform_for_Humanoid_Robot/Genie_Sim_3.0__A_High-Fidelity_Comprehensive_Simulation_Platform_for_Humanoid_Robot.html)
- [Genie Sim GitHub](https://github.com/AgibotTech/genie_sim)
- [RoboColiseum 官网](https://robocoliseum.ai/)
