---
type: entity
tags: [sim2real, tooling, deployment, hmi-opensource-table, repo, inria]
status: complete
updated: 2026-12-12
project_id: mc-rtc
code: https://github.com/jrl-umi3218/mc_rtc
repository_owner: jrl-umi3218
original:
  - ../../sources/repos/mc-rtc.md
summary: "mc_rtc：有限状态机负责行为切换，任务栈和接触管理在实时循环内共同求解姿态、行走与操作目标。日志、GUI和机器人模块把学习策略接入WBC时的命令、约束和失败位置完整暴露出来。"
related:
  - ../concepts/sim2real.md
  - ../entities/isaac-lab.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/hmi-opensource-projects-coverage.md
sources:
  - ../../sources/repos/mc-rtc.md
  - ../../sources/repos/humanoid-motion-intelligence.md
---

# mc_rtc

[mc_rtc](https://github.com/jrl-umi3218/mc_rtc) 收录于具身智能研究室 [开源项目主表](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E5%BC%80%E6%BA%90%E9%A1%B9%E7%9B%AE%E4%B8%BB%E8%A1%A8.md) 的「工程与实机部署」分组，是本库为该入口建立的独立详情节点。

## 一句话定义

有限状态机负责行为切换，任务栈和接触管理在实时循环内共同求解姿态、行走与操作目标。日志、GUI和机器人模块把学习策略接入WBC时的命令、约束和失败位置完整暴露出来。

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

`MCGlobalController` 管理控制器和观测器并交付输出模型；控制由选中的 `MCController` 子类完成。FSM 是一种可选子类，不是每个周期一定经过 FSM。

```mermaid
flowchart LR
    A[机器人接口提供状态] --> B[全局控制器与观测器]
    B --> C[执行当前控制器]
    C --> D[任务和接触进入控制求解]
    D --> E[转换输出模型和命令]
    E --> F[仿真或设备驱动]
```

## 工程实践

从无真机的 ticker 检查状态切换与任务设置，再用相应驱动做仿真/真机验证。对接实际机体时核对控制步长、编码器顺序、控制/输出模型转换、观测器初始化、求解失败和日志是否启用。

## 局限与风险

Ticker 模拟传感输入，不证明依赖接触传感和外部驱动的真机行为。框架提供接口、状态与诊断，不自动保证控制频率；观察、求解、通信和 GUI 的开销需分别测量。

## 源码运行时序图

入口：独立周期运行工具 `mc_rtc_ticker`（`utils/mc_rtc_ticker.cpp`），或由外部仿真/真机驱动周期调用 `MCGlobalController::setEncoderValues` 与 `MCGlobalController::run`。

```mermaid
sequenceDiagram
    autonumber
    participant Main as utils/mc_rtc_ticker.cpp main
    participant Tk as src/mc_control/Ticker.cpp Ticker
    participant GC as mc_global_controller.cpp MCGlobalController
    participant FSM as fsm/Controller.cpp & Executor.cpp
    participant MC as MCController.cpp & qpsolver
    participant Srv as ControllerServer & Logger

    Main->>Tk: 构造 Ticker(config) 并调用 ticker.run()
    Tk->>GC: 构造 MCGlobalController (加载全局插件与控制器插件)
    Tk->>Tk: simulate_sensors() 注入初始编码器/基座状态
    Tk->>GC: gc_.init() 触发 initController() 与 resetObserverPipelines()
    loop Ticker::run() 步进循环
        Tk->>Tk: step() 调用 simulate_sensors() 更新传感器输入
        Tk->>GC: gc_.run()
        GC->>GC: 检查 next_controller_ 热切换并调用 plugins_before_->before()
        GC->>MC: controller_->runObserverPipelines()
        GC->>FSM: controller_->run()
        alt 控制器为 fsm::Controller
            FSM->>FSM: executor_.run() 执行 state_->run() 与状态转移检查
            FSM->>MC: MCController::run(fType)
        end
        MC->>MC: 更新接触条件；调用所选求解后端
        GC->>GC: converters_ 转换输出机器人并执行 grippers->run()
        GC->>Srv: 启用 GUI 时处理请求并发布
        GC->>GC: plugins_after_ 调用 after()
        GC->>Srv: 启用 logging 时记录
    end
```

图依据：`jrl-umi3218/mc_rtc` 固定提交 `74942d46`实际核读 `README.md`、`utils/mc_rtc_ticker.cpp`、`src/mc_control/Ticker.cpp`、`src/mc_control/mc_global_controller.cpp`、`src/mc_control/fsm/Controller.cpp`、`src/mc_control/fsm/Executor.cpp` 与 `src/mc_control/MCController.cpp`；未进行本地编译运行。

## 关联页面

- [逆动力学控制](../methods/inverse-dynamics-control.md)：区分任务、接触约束与控制器求解。
- [人形行走](../tasks/humanoid-locomotion.md)：用驱动、观测与任务接口验证从仿真到机体的步态闭环。

- [sim2real](../concepts/sim2real.md)
- [isaac-lab](../entities/isaac-lab.md)
- [Humanoid Motion Intelligence](./humanoid-motion-intelligence.md)
- [开源主表覆盖索引](../queries/hmi-opensource-projects-coverage.md)
- [Centroidal NMPC + WBC 栈](../methods/centroidal-nmpc-wbc-stack.md)：对照结合质心规划与全身控制实现多接触姿态与行走目标的经典控制栈。
- [Robot Control System Architecture · 机器人控制系统架构](../methods/robot-control-architecture.md)：理解将行为状态机、任务层控制律与真机硬件接口分层的控制系统架构。

## 参考来源

- [官方 README 与源码固定版本](https://github.com/jrl-umi3218/mc_rtc/tree/74942d467e4bb7dc294d7c8ae77244e8a2511ad6)。

- [mc_rtc 来源归档](../../sources/repos/mc-rtc.md)
- [Humanoid Motion Intelligence 仓库归档](../../sources/repos/humanoid-motion-intelligence.md)
- [开源项目主表（上游）](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E5%BC%80%E6%BA%90%E9%A1%B9%E7%9B%AE%E4%B8%BB%E8%A1%A8.md)

## 推荐继续阅读

- [官方入口](https://github.com/jrl-umi3218/mc_rtc)
- [Humanoid Motion Intelligence 知识库实体页](./humanoid-motion-intelligence.md)
