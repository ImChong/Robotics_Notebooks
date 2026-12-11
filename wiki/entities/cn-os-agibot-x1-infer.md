---
type: entity
tags: [repo, china-embodied-opensource, open-source, project]
status: complete
updated: 2026-12-12
project_id: agibot-x1-infer
code: https://github.com/AgibotTech/agibot_x1_infer
original:
  - ../../sources/repos/agibot_x1_infer.md
related:
  - ../overview/china-domestic-embodied-opensource-76-companies-technology-map.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/china-domestic-opensource-424-coverage.md
sources:
  - ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
  - ../../sources/repos/agibot_x1_infer.md
summary: "智元机器人 开源项目 agibot_x1_infer（部署运行时）：策略部署运行时：加载训练策略、下发关节命令…"
institutions:
  - agibot
---

# agibot_x1_infer（灵犀 X1 策略部署）

## 一句话定义

**agibot_x1_infer** 是 [智元机器人](https://github.com/AgibotTech) 公开的 **部署运行时** 开源项目：策略部署运行时：加载训练策略、下发关节命令

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SDK | Software Development Kit | 真机控制与状态读取接口 |
| RL | Reinforcement Learning | 强化学习训练与策略优化 |
| VLA | Vision-Language-Action | 视觉–语言–动作统一策略 |
| Sim2Real | Simulation to Real | 仿真策略迁移真机 |
| URDF | Unified Robot Description Format | 机器人描述与仿真资产 |

## 为什么重要

- 收录于 [国内具身智能开源全景（76 家 · 424 项）](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md) 的 **第一层** 分组。
- 与 [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md) 同源策展；本页为 **独立详情节点**，便于从公司清单跳到机制与入口说明。

## 核心原理

控制模块把手柄指令、关节状态与 IMU 数据组装为策略观测。ONNX 策略按降采样节拍产生动作；控制主循环用配置中的缩放和初始关节角把动作恢复为位置目标。DCU 驱动把关节空间命令转换到电机空间，再由 EtherCAT 执行。

```mermaid
flowchart LR
    A[手柄命令] --> C[控制状态机与观测]
    B[关节反馈与 IMU] --> C
    C --> D[ONNX 策略推理]
    D --> E[缩放与关节目标]
    E --> F[传动映射与 DCU]
    F --> B
```

## 工程实践

- 对照 [X1 训练仓](cn-os-agibot-x1-train.md) 的导出约定和部署配置，核对观测顺序、位置零点、动作缩放与关节顺序；ONNX 文件可以加载并不表示这些约定一致。
- 单独记录控制主循环与策略推理的频率，检查从传感器样本到关节命令的延迟。配置的控制频率不能替代实测时延。

## 局限与风险

固定版本的源码阅读只覆盖图下列出的公开调用链；未编译、未运行仿真或真机，未核验 XyberController 内部实现与完整限位策略。仿真配置和真机 EtherCAT 配置不是同一条执行路径。

## 源码运行时序图

入口：`./aimrt_main --cfg_file_path=./cfg/x1_cfg.yaml`（`src/install/linux/bin/run.sh`；仿真用 `run_sim.sh` + `x1_cfg_sim.yaml`）。`aimrt_main` 是 AimRT 运行时，按配置从 `libpkg1.so`（`src/pkg/pkg1/pkg_main.cc`）加载 `JoyStickModule`、`ControlModule`、`DcuDriverModule` 三个模块，模块间通过 AimRT channel（`/cmd_vel_limiter`、`/imu/data`、`/joint_states`、`/joint_cmd` 等话题）通信。

```mermaid
sequenceDiagram
    participant Main as aimrt_main (x1_cfg.yaml)
    participant Joy as JoyStickModule (joy_stick_module.cc)
    participant Ctl as ControlModule (control_module.cc)
    participant RL as RLController (rl_controller.cc)
    participant Dcu as DcuDriverModule (dcu_driver_module.cc)
    participant Xyber as XyberController (EtherCAT)

    Main->>Joy: Initialize / Start，executor joy_stick_pub_thread 跑 MainLoop
    Main->>Ctl: Initialize 读 rl_x1.yaml，建 state_machine_ 与各 controller，订阅话题
    Main->>Dcu: Initialize 读 dcu_x1.yaml，InitTransmission，订阅 /joint_cmd
    Main->>Ctl: Start，executor rl_control_pub_thread 跑 MainLoop
    Main->>Dcu: Start，起 PublishLoop 线程
    Dcu->>Xyber: Start(ifname, cycle_time_ns)，EnableActuator
    loop 每个手柄周期
        Joy->>Ctl: Publish Twist 到 /cmd_vel_limiter，按键 Float32 到 /walk_mode 等 trigger_topic
    end
    Ctl->>Ctl: 触发回调 state_machine_.OnEvent(trigger_topic)，对当前 controller 调 RestartController
    Ctl->>RL: 回调 SetCmdData(Twist)
    loop PublishLoop
        Dcu->>Xyber: GetPosition / GetVelocity / GetEffort
        Dcu->>Dcu: transmission_.TransformActuatorToJoint
        Dcu->>Ctl: Publish /joint_states 与 /imu/data
    end
    Ctl->>RL: 回调 SetJointStateData / SetImuData（先减 joint_offset）
    loop MainLoop，control_frequecy=1000 Hz
        Ctl->>RL: Update()
        RL->>RL: UpdateStateEstimation
        Note over RL: 每 decimation 拍：ComputeObservation（sin/cos 相位、速度指令、关节、上次动作、IMU）
        RL->>RL: ComputeActions，ONNX session_ptr_->Run(rl_walk_leg.onnx)，裁剪 actions_clip
        Ctl->>RL: GetJointCmdData()，pos_des = action*action_scale+init_state，低通后发出
        Ctl->>Dcu: Publish /joint_cmd (JointCommand)
        Dcu->>Dcu: JointCmdCallback，transmission_.TransformJointToActuator
        Dcu->>Xyber: SetMitCmd(name, pos, vel, effort, kp, kd)
    end
```

图依据：AgibotTech/agibot_x1_infer@9e0b818，读过 README.md、src/install/linux/bin/run.sh、cfg/x1_cfg.yaml、src/pkg/pkg1/pkg_main.cc、src/module/control_module/{src/control_module.cc,src/rl_controller.cc,cfg/rl_x1.yaml}、src/module/dcu_driver_module/src/dcu_driver_module.cc、src/module/joy_stick_module/src/joy_stick_module.cc（`/imu/data` 在 DcuDriverModule 内发布；XyberController 内部实现与 `sim_module` 未读）。

## 关联页面

- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [AI 模型推理与服务部署](../methods/ai-model-serving-inference.md)：对照运行时的输入、输出与资源。
- [机器人控制系统架构](../methods/robot-control-architecture.md)：了解策略与执行接口。

## 参考来源

- [agibot_x1_infer 源码归档](../../sources/repos/agibot_x1_infer.md)（<https://github.com/AgibotTech/agibot_x1_infer>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)

- 源码核对（2026-11-02）：AgibotTech/agibot_x1_infer@9e0b818，读过 README.md、src/install/linux/bin/run.sh、cfg/x1_cfg.yaml、src/pkg/pkg1/pkg_main.cc、control_module/{control_module.cc,rl_controller.cc,rl_x1.yaml}、dcu_driver_module.cc、joy_stick_module.cc；时序图依据以上文件，未运行代码。

## 推荐继续阅读

- [智元机器人 官方组织](https://github.com/AgibotTech)
