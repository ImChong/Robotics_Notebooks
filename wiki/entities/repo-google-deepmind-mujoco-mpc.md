---
type: entity
status: complete
project_id: repo-google-deepmind-mujoco-mpc
updated: '2026-12-10'
tags:
- repo
- github
summary: google-deepmind/mujoco_mpc 的独立仓库级详情；Google DeepMind 基于 MuJoCo 的实时模型预测控制（MJPC）应用、规划器与 Python/gRPC 接口框架。
code: https://github.com/google-deepmind/mujoco_mpc
repository_owner: google-deepmind
original:
- ../../sources/repos/repo-google-deepmind-mujoco-mpc.md
sources:
- ../../sources/repos/repo-google-deepmind-mujoco-mpc.md
related:
- ../methods/engineering-simulation-workflow.md
- ../methods/robot-simulation-integration.md
---

# mujoco_mpc 仓库详情 | google-deepmind/mujoco_mpc

## 一句话定义

`google-deepmind/mujoco_mpc`（MJPC）是 Google DeepMind 开源的基于 MuJoCo 的实时预测控制应用与算法框架，在同一套多线程仿真内核下支持 Predictive Sampling、iLQG、梯度下降与交叉熵等多种在线轨迹规划器。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| MPC | Model Predictive Control | 实时滚动时域优化机器人控制策略的核心范式 |
| MJPC | MuJoCo MPC | 本仓库提供的交互式实时预测控制应用与框架 |
| iLQG | Iterative Linear Quadratic Gaussian | 仓库内置的基于二阶导数/逆向传播的规划器之一 |
| gRPC | gRPC Remote Procedure Calls | `mjpc/grpc/` 与 `python/` 之间通信的远程过程调用协议 |

## 为什么重要

在接触密集型的足式运动、灵巧手操作与双臂协同任务中，离线强化学习往往缺乏交互调参的即时反馈。MJPC 将 MuJoCo 物理步进、CPU 多线程并行轨迹 rollout、实时交互 GUI（支持鼠标拖拽扰动与代价权重在线调节）以及 gRPC/Python 控制接口融为一体，使研究者能够直接验证代价函数设计与采样/梯度规划器在复杂接触任务中的实时可行性。

## 核心机制与资料入口

仓库以 C++ 核心库 `mjpc/` 为中枢，通过 CMake `FindOrFetch` 自动拉取固定版本的 `mujoco`、`mujoco_menagerie`、`dm_control`、`abseil-cpp` 与 `googletest`：

1. **应用启动与主循环（`mjpc/main.cc`、`mjpc/app.cc`）**：`main()` 解析 `--task` 标志（默认 `"Quadruped Flat"`）并从 `mjpc::GetTasks()` 匹配任务后调用 `mjpc::StartApp()`。运行时注册 MuJoCo `controller()` 与 `sensor()` 回调：`controller()` 调用 `sim->agent->ActivePlanner().ActionFromPolicy()` 读取当前最优策略动作写入 `data->ctrl`，`sensor()` 在规划模型线程中调用 `ResidualFn::Residual()` 计算残差代价。
2. **智能体、规划器与估计器（`mjpc/agent.cc`、`planners/`、`estimators/`）**：`mjpc::Agent` 维护独立于主仿真的模型副本，要求模型所有执行器均配置 `ctrlrange` 限幅，并协调多种规划器（`sampling`、`cross_entropy`、`gradient`、`ilqg`、`ilqs`、`sample_gradient`、`robust`）与估计器（`GroundTruth`、`Kalman`、`Unscented`、`Batch`）。各规划器利用 `ThreadPool` 并行执行多条样条参数化轨迹回滚并更新标称策略。
3. **任务资产、gRPC 服务与 Python API（`mjpc/tasks/`、`mjpc/grpc/`、`python/`）**：内置四足、灵巧手（Allegro）、双臂（ALOHA）、Humanoid 动作跟踪与交互等 XML/C++ 任务；通过 `MJPC_BUILD_GRPC_SERVICE` 与 `python/setup.py`（编译 `agent.proto` 等 gRPC Stub）支持在 Python 中驱动 Agent、Direct 优化或滤波器服务。

### 项目流程

```mermaid
flowchart LR
    A["任务定义 (XML 模型与 ResidualFn 残差)"] --> B["mjpc::Agent 初始化模型、规划器与估计器"]
    B --> C["主仿真循环与 GLFW/GUI 交互"]
    C --> D["规划线程：ThreadPool 并行采样 / 求导 rollout"]
    D --> E["更新最优样条策略 BestTrajectory()"]
    E --> F["controller() 回调输出 ActionFromPolicy 至 data->ctrl"]
    F --> C
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant CLI as "mjpc/main.cc (main)"
    participant App as "mjpc/app.cc (StartApp)"
    participant Agent as "mjpc::Agent"
    participant Planner as "ActivePlanner (如 CrossEntropyPlanner)"
    participant MuJoCo as "MuJoCo 仿真回调 (controller / sensor)"

    CLI->>App: "解析 --task 并调用 StartApp(tasks, task_id)"
    App->>Agent: "Initialize(model) 检查执行器限幅并初始化规划器与估计器"
    loop "实时仿真与规划周期"
        MuJoCo->>Agent: "controller() 回调读取状态时间"
        Agent->>Planner: "ActionFromPolicy(data->ctrl, state, time)"
        Planner-->>MuJoCo: "写入控制量并执行物理步进"
        App->>Planner: "在规划线程调用 OptimizePolicy(horizon, pool)"
        Planner->>MuJoCo: "通过 sensor() 回调并行 rollout 评估 ResidualFn 代价"
    end
```

> 图依据：`mjpc/main.cc`、`mjpc/app.cc`、`mjpc/agent.cc` 与 `mjpc/planners/cross_entropy/planner.cc`。

## 工程实践

- **编译工具链与环境**：README 明确已在 Ubuntu 20.04（`clang-12` + `ninja`）与 macOS-12 上测试；启用 `-DMJPC_BUILD_GRPC_SERVICE=ON` 时，首次 CMake 配置拉取 gRPC 依赖耗时较长（约 10–20 分钟）。
- **模型约束**：`Agent::Initialize()` 会显式检查 `model_->actuator_ctrllimited[i]`，任何未设置控制限幅的执行器都会触发 `mju_error` 中止，自定义 MuJoCo XML 任务时必须补全限幅。
- **Python 绑定排错**：`README` 提示若 `python/setup.py` 编译中途中断或失败，需删除 `build/` 目录及 `python/` 下的生成产物后重新构建，并可运行 `python "mujoco_mpc/agent_test.py"` 或 `demos/agent/cartpole_gui.py` 验证。
- **研究原型边界**：仓库采用 Apache-2.0 协议，但 README 明确标注为研究原型而非官方支持的商业产品（`This is not an officially supported Google product`）。

## 局限

本文档仅在固定提交 `ff572a2` 对 CMake 构建脚本、C++ 核心源码与 Python 打包脚本进行静态核对，未执行实际 C++ 编译、gRPC 服务构建或 GUI/Python 仿真运行验证；仓库提供的默认参数与代价权重针对示例任务调优，迁移到新硬件时需自行核对动力学精度与实时频率。

## 关联页面

- [engineering-simulation-workflow](../methods/engineering-simulation-workflow.md)
- [robot-simulation-integration](../methods/robot-simulation-integration.md)

## 参考来源

- [上游 GitHub](https://github.com/google-deepmind/mujoco_mpc)
- [核对的 README](https://github.com/google-deepmind/mujoco_mpc/blob/ff572a21e7c2bf9fda62e1862a758da7e9a8719b/README.md)
- [构建配置 CMakeLists.txt](https://github.com/google-deepmind/mujoco_mpc/blob/ff572a21e7c2bf9fda62e1862a758da7e9a8719b/CMakeLists.txt)
- [主入口 mjpc/main.cc](https://github.com/google-deepmind/mujoco_mpc/blob/ff572a21e7c2bf9fda62e1862a758da7e9a8719b/mjpc/main.cc)
- [应用循环 mjpc/app.cc](https://github.com/google-deepmind/mujoco_mpc/blob/ff572a21e7c2bf9fda62e1862a758da7e9a8719b/mjpc/app.cc)
- [智能体协调 mjpc/agent.cc](https://github.com/google-deepmind/mujoco_mpc/blob/ff572a21e7c2bf9fda62e1862a758da7e9a8719b/mjpc/agent.cc)
- [档案与版本信息](../../sources/repos/repo-google-deepmind-mujoco-mpc.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
