---
type: entity
tags: [sim2real, tooling, deployment, hmi-opensource-table, repo, meta]
status: complete
updated: 2026-12-12
project_id: hydra-config
code: https://github.com/hydra-ecosystem/hydra
repository_owner: hydra-ecosystem
original:
  - ../../sources/repos/hydra-config.md
summary: "Hydra：通过分层配置组合、命令行覆盖和多运行扫描管理训练实验，可将机器人、任务、奖励与算法配置拆开复用；启动器插件还能把同一实验提交到本机、集群或调度系统。"
related:
  - ../concepts/sim2real.md
  - ../entities/isaac-lab.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/hmi-opensource-projects-coverage.md
sources:
  - ../../sources/repos/hydra-config.md
  - ../../sources/repos/humanoid-motion-intelligence.md
---

# Hydra

[Hydra](https://github.com/hydra-ecosystem/hydra) 收录于具身智能研究室 [开源项目主表](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E5%BC%80%E6%BA%90%E9%A1%B9%E7%9B%AE%E4%B8%BB%E8%A1%A8.md) 的「工程与实机部署」分组，是本库为该入口建立的独立详情节点。

## 一句话定义

通过分层配置组合、命令行覆盖和多运行扫描管理训练实验，可将机器人、任务、奖励与算法配置拆开复用；启动器插件还能把同一实验提交到本机、集群或调度系统。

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

Defaults List 决定组合次序与配置组选择。CLI 覆盖在组合时生效；多运行中 sweeper 生成每次运行的覆盖集合，launcher 为作业加载组合配置后调用相同任务函数。

```mermaid
flowchart LR
    A[配置组和 Defaults List] --> B[组合配置]
    C[命令行覆盖或扫描] --> B
    B --> D[进入任务或交给 launcher]
    D --> E[应用执行并记录运行配置]
```

## 源码运行时序图

以下时序图基于官方仓库 `hydra-ecosystem/hydra` 固定提交 `6886cc2e`（由 `facebookresearch` 迁移，沿用原节点，MIT）核心入口与运行链路核读整理：
- 核对源码路径：`hydra/main.py`、`hydra/_internal/utils.py`、`hydra/_internal/hydra.py`、`hydra/_internal/core_plugins/basic_sweeper.py`、`hydra/_internal/core_plugins/basic_launcher.py`、`hydra/core/utils.py`

```mermaid
sequenceDiagram
  autonumber
  participant App as "用户任务函数 @hydra.main"
  participant Main as "hydra/main.py"
  participant Utils as "hydra/_internal/utils.py"
  participant HydraObj as "Hydra (hydra/_internal/hydra.py)"
  participant Sweeper as "BasicSweeper / BasicLauncher"
  participant Job as "run_job (hydra/core/utils.py)"

  App->>Main: 调用 decorated_main(cfg_passthrough=None)
  Main->>Main: get_args_parser().parse_intermixed_args()
  Main->>Utils: _run_hydra(args, task_function, config_path, config_name)
  Utils->>Utils: create_automatic_config_search_path(...)
  Utils->>HydraObj: Hydra.create_main_hydra2(task_name, search_path)
  Utils->>HydraObj: config_loader.parse_overrides() & get_mode()
  Utils->>Utils: _run_app(...) 判断 RunMode
  alt RunMode.RUN 单次运行
    Utils->>HydraObj: hydra.run(config_name, task_function, overrides)
    HydraObj->>HydraObj: compose_config(RunMode.RUN) & Callbacks.on_run_start
    HydraObj->>Job: run_job(...) / _run_job(...)
    Job->>Job: 剥离 hydra 键为 task_cfg；开启 output_subdir 时保存配置快照
    Job->>App: callbacks.on_job_start -> task_function(task_cfg)
    App-->>Job: return_value / JobStatus
    Job-->>HydraObj: callbacks.on_job_end -> JobReturn
    HydraObj-->>Utils: callbacks.on_run_end
  else RunMode.MULTIRUN 多运行扫描
    Utils->>HydraObj: hydra.multirun(config_name, task_function, overrides)
    HydraObj->>HydraObj: compose_config(RunMode.MULTIRUN) & on_multirun_start
    HydraObj->>Sweeper: Plugins.instantiate_sweeper() -> BasicSweeper.sweep()
    Sweeper->>Sweeper: split_arguments() & validate_batch_is_legal()
    loop 每个扫描批次
      Sweeper->>Sweeper: BasicLauncher.launch(batch, initial_job_idx)
      Sweeper->>Job: load_sweep_config() -> run_job(...)
      Job->>App: task_function(task_cfg)
      App-->>Job: JobReturn
    end
    HydraObj-->>Utils: callbacks.on_multirun_end
  end
```

## 工程实践

把机器人、任务、奖励、训练器放在独立配置组，并存每次运行的覆盖项、数据及代码版本。先用单跑验证最终组合与路径，再扫种子或奖励权重；同一输出目录不能代替独立检查点和环境追踪。

## 局限与风险

默认 BasicLauncher 在本地顺序运行，集群调度和并行依赖相应插件/环境。切换 Hydra 版本时要明确版本及工作目录行为；即使保存了组合配置，也不能自动复现外部数据、仿真器、依赖或 GPU 非确定性。

## 关联页面

- [PPO](../methods/ppo.md)：拆开环境、奖励和算法配置之后，按固定评测协议比较多种种子。
- [Sim2Real 迁移流程](../methods/sim2real-transfer-workflow.md)：用显式配置保存不同后端和硬件的接口差异。

- [sim2real](../concepts/sim2real.md)
- [isaac-lab](../entities/isaac-lab.md)
- [Humanoid Motion Intelligence](./humanoid-motion-intelligence.md)
- [开源主表覆盖索引](../queries/hmi-opensource-projects-coverage.md)
- [机器人策略学习流程 · Robot Policy Learning](../methods/robot-policy-learning.md)：用于拆分并组合机器人、任务、奖励与训练算法配置，支撑策略学习实验管理。
- [Robot Simulation Integration · 机器人仿真环境集成](../methods/robot-simulation-integration.md)：在仿真训练管线中统一管理环境参数、命令行覆盖与多运行扫描调度。

## 参考来源

- [官方 README 与源码固定版本](https://github.com/hydra-ecosystem/hydra/tree/6886cc2ee9d7a40bed4a1d5959a3f97fa58f71c4)。

- [Hydra 来源归档](../../sources/repos/hydra-config.md)
- [Humanoid Motion Intelligence 仓库归档](../../sources/repos/humanoid-motion-intelligence.md)
- [开源项目主表（上游）](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E5%BC%80%E6%BA%90%E9%A1%B9%E7%9B%AE%E4%B8%BB%E8%A1%A8.md)

## 推荐继续阅读

- [官方入口](https://github.com/hydra-ecosystem/hydra)
- [Humanoid Motion Intelligence 知识库实体页](./humanoid-motion-intelligence.md)
