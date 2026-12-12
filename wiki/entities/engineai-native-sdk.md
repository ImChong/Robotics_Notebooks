---
original: ../../sources/notes/inbound-health-200-r167-engineai-native-sdk.md
type: entity
tags: [sim2real, tooling, deployment, hmi-opensource-table, repo, engineai]
status: complete
updated: 2026-12-12
summary: "EngineAI Native SDK：配置文件定义FSM、机器人参数和策略资源，Runner把IMU与关节反馈整理成观测，再发送PD关节命令。MuJoCo回放、远程下发、ROS 2监测和紧急回退共同构成模型导出后的部署检查链。"
related:
  - ../concepts/sim2real.md
  - ../entities/isaac-lab.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/hmi-opensource-projects-coverage.md
sources:
  - ../../sources/notes/inbound-health-200-r167-engineai-native-sdk.md
  - ../../sources/repos/engineai-native-sdk.md
  - ../../sources/repos/humanoid-motion-intelligence.md
---

# EngineAI Native SDK

[EngineAI Native SDK](https://github.com/engineai-robotics/engineai_robotics_native_sdk) 收录于具身智能研究室 [开源项目主表](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E5%BC%80%E6%BA%90%E9%A1%B9%E7%9B%AE%E4%B8%BB%E8%A1%A8.md) 的「工程与实机部署」分组，是本库为该入口建立的独立详情节点。

## 一句话定义

配置文件定义FSM、机器人参数和策略资源，Runner把IMU与关节反馈整理成观测，再发送PD关节命令。MuJoCo回放、远程下发、ROS 2监测和紧急回退共同构成模型导出后的部署检查链。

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

### 在技术路线中的位置

| 字段 | 内容 |
|------|------|
| 主表分组 | 工程与实机部署 |
| 官方入口 | https://github.com/engineai-robotics/engineai_robotics_native_sdk |
| 开源状态（据主表） | 已开源（以官方仓库 README 为准） |

主表给出的技术定位可压缩为：

> 配置文件定义FSM、机器人参数和策略资源，Runner把IMU与关节反馈整理成观测，再发送PD关节命令。MuJoCo回放、远程下发、ROS 2监测和紧急回退共同构成模型导出后的部署检查链。

阅读时建议抓住三点：**(1) 输入是什么数据或观测；(2) 输出是参考轨迹、策略、数据还是中间件能力；(3) 公开材料能否支撑训练/部署复现。**

### 流程直觉（对照主表叙事）

```mermaid
flowchart LR
  A["上游数据 / 观测 / 配置"] --> B["EngineAI Native SDK"]
  B --> C["下游策略 / 部署 / 评测"]
```

具体模块边界以官方文档为准；本页不替代 README。

## 源码运行时序图

以下时序图依据官方仓库 `main` 分支源码核对绘制（`run.sh`、`scripts/run_mujoco.sh`、`src/executor/main.cc`、`core/include/app/app.h`、`core/registry/auto_register_runners.cc`、`src/runner/rl_lab/src/rl_lab_runner.cc`、`src/runner/ros2_bridge/src/ros2_bridge_runner.cc`、`src/ros2_node/src/ros2_node_interface.cc`、`simulation/mujoco/main.cc` 及 `assets/config/pm01_edu/{mode.yaml,task_resident/sim.yaml,task_motion/default.yaml,rl_lab/default.yaml}`）。

```mermaid
sequenceDiagram
  autonumber
  participant MJ as MuJoCo (simulation/mujoco/main.cc)
  participant EXE as Executor (src/executor/main.cc)
  participant APP as App / Scheduler (core/include/app/app.h)
  participant DS as DataStore (data_store)
  participant RL as RlLabRunner (rl_lab_runner.cc)
  participant MNN as MNNModel (.mnn policy)
  participant ROS as Ros2BridgeRunner / Ros2NodeInterface

  MJ->>MJ: scripts/run_mujoco.sh 启动 LcmSubscriber/LcmPublisher 与 mjcb_control
  EXE->>APP: ./run.sh 启动 src_executor，调用 RegisterApps() 与 RunMain()
  APP->>APP: RegisterAllRunners() 并按 mode.yaml 加载 sim/robot 任务配置
  APP->>RL: 手柄触发 FSM 状态切换 (task_motion/default.yaml) 调用 Enter()
  RL->>MNN: 加载 rl_lab/default.yaml 中 policy_file (.mnn) 与观测历史缓冲
  loop 控制周期 (control_dt = 0.01s)
    MJ-->>DS: LCM 发布 SimState -> sim_subscribe_runner 更新关节/IMU 状态
    DS-->>RL: Run() 读取 q_real_/qd_real_、imu_info 与 gamepad_info
    RL->>RL: UpdateRobotBaseOrientation() + UpdateRemoteCommand() + CalculateObservation()
    RL->>MNN: CalculateMotorCommand() 调用 mlp_net_->Inference(obs)
    MNN-->>RL: 返回动作增量并计算 PD 目标位置 q_des_
    RL->>DS: SendMotorCommand() 写入 ControlOutput (q_des_, kp, kd, tau_ff)
    DS-->>MJ: sim_publish_runner / motor_runner 下发控制指令至 MuJoCo 或硬件
    DS-->>ROS: Ros2NodeInterface 周期发布 /hardware/joint_state 与 /hardware/imu_info
  end
```

## 工程实践

1. **先核入口类型**：若是 GitHub/Gitee 仓库，从 README 的安装、训练与部署章节入手；若是项目页/论文，先确认是否已挂代码或权重。
2. **对齐本体与接口**：人形项目需核对关节顺序、控制频率、观测契约与仿真后端（Isaac / MuJoCo 等）是否与本机栈一致。
3. **按主表定位做消融**：主表强调的可分拆实验切口（例如只换重定向约束、只换部署层）应优先验证，避免一上来全链路重训。
4. **记录开源边界**：若仅有权重、Sim2Sim 或说明文档，不要假设训练管线可复现。

| 检查项 | 建议 |
|--------|------|
| 许可与星标时效 | 以官方仓库页面为准 |
| 支持机器人 / 仿真 | 读 assets 与 task 配置 |
| 真机入口 | 查找 SDK、ROS、ONNX/JIT 导出说明 |

## 局限与风险

- **主表是策展摘要**：细节、指标与许可以一手来源为准；本页只做知识库节点与导航。
- **开源状态可能变化**：标为待发布的项目后续可能放码；已开源仓库也可能拆分或迁移路径。
- **不要与同名论文页混淆**：若本库另有 `paper-*` 深读页，以论文页承载方法细节，本实体页侧重工程入口与选型。

## 关联页面

- [PID Control（比例-积分-微分控制）](../methods/pid-control.md) — Runner 的 PD 关节命令需与观测整理、推理周期及 FSM 回退分层检查。
- [Humanoid Locomotion (人形机器人移动)](../tasks/humanoid-locomotion.md) — MuJoCo 回放与真机部署应以全身稳定性和异常回退验收，不能只看模型成功加载。

- [sim2real](../concepts/sim2real.md)
- [isaac-lab](../entities/isaac-lab.md)
- [Humanoid Motion Intelligence](./humanoid-motion-intelligence.md)
- [开源主表覆盖索引](../queries/hmi-opensource-projects-coverage.md)

## 参考来源

- [一手资料核对](../../sources/notes/inbound-health-200-r167-engineai-native-sdk.md)。公开工具链分别提供 x86_64 原生构建与 aarch64 交叉构建，以及针对不同 ROS 2 发行版的构建选择。 原生编译或 MuJoCo 可运行不证明控制接口、底层通信或对应硬件状态机已经验收。

- [EngineAI Native SDK 来源归档](../../sources/repos/engineai-native-sdk.md)
- [Humanoid Motion Intelligence 仓库归档](../../sources/repos/humanoid-motion-intelligence.md)
- [开源项目主表（上游）](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E5%BC%80%E6%BA%90%E9%A1%B9%E7%9B%AE%E4%B8%BB%E8%A1%A8.md)

## 推荐继续阅读

- [官方入口](https://github.com/engineai-robotics/engineai_robotics_native_sdk)
- [Humanoid Motion Intelligence 知识库实体页](./humanoid-motion-intelligence.md)
