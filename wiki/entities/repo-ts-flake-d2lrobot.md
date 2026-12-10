---
type: entity
status: complete
project_id: repo-ts-flake-d2lrobot
updated: '2026-12-10'
tags:
- repo
- github
summary: ts-flake/d2lrobot 的仓库级技术解析；整理其 embodied (XLeRobot VR/SO101-yaw)、ml (Diffusion Policy/Notebook) 与 sim (Genesis/Isaac Sim/RoboTwin) 三大板块实际内容与边界。
code: https://github.com/ts-flake/d2lrobot
repository_owner: ts-flake
original:
- ../../sources/repos/repo-ts-flake-d2lrobot.md
sources:
- ../../sources/repos/repo-ts-flake-d2lrobot.md
related:
- ../methods/ai-benchmark-evaluation.md
- ../methods/engineering-simulation-workflow.md
---

# d2lrobot 仓库详情 | ts-flake/d2lrobot

## 一句话定义

`ts-flake/d2lrobot` 是采用 Apache-2.0 协议开源的个人机器人学习与实践合集仓库，以 `embodied/`、`ml/` 与 `sim/` 三条主线汇集了 XLeRobot VR 遥操作、SO101-yaw CAD 改件、Diffusion Policy 教学代码及 Genesis/Isaac Sim/RoboTwin 仿真实践。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| VR | Virtual Reality | `embodied/xlerobot/XLeVR` 通过浏览器 WebXR/WebSocket 采集手柄位姿进行双臂遥操作的输入端 |
| IK | Inverse Kinematics | `RRKinematics` 与 `AnalyticalInverseKinematicsDeltaToJoints` 执行的末端增量到关节角映射 |
| UNet | U-Net Convolutional Architecture | `ml/diffusion_policy/conditional_unet_1d.py` 实现的一维条件时序去噪网络 |
| CAD | Computer-Aided Design | `embodied/so101_yaw_follower` 与 `jetson` 目录下提供的 `.step`/`.3mf` 三维机械结构文件 |

## 为什么重要

不同于单一论文或单一框架仓库，`d2lrobot` 展示了具身智能学习者从底层算法练习（Diffusion Policy 的 GroupNorm 替换与 ConditionalUnet1D、Fourier 特征、Gymnasium 练习）、物理仿真（Genesis MJCF 场景、Isaac Sim UR5e MoveIt 容器、RoboTwin 机械臂接入）到真机系统集成（SO-101 腕部偏航改型、XLeRobot VR/PS5 手柄遥操作）的全链路笔记与原型代码。

## 核心机制与资料入口

因仓库根目录不含 `README.md`，需按 `embodied/`、`ml/`、`sim/` 三个子目录直接定位资料与可执行代码：

1. **真机遥操作与结构改件（`embodied/`）**：
   - `embodied/xlerobot/`：基于 XLeRobot 改造的 LeRobot 处理器风格遥操作插件包，由 `XLeVR/xlevr/inputs/vr_ws_server.py` 接收浏览器 VR 控制器状态，再经 `teleoperate_vr.py` 构建 `RobotProcessorPipeline`（`AnalyticalInverseKinematicsDeltaToJoints`、`JointClipNormValue`、`EMAJointAction` 等）驱动 `XLeRobot` / `XLeRobotYaw`；该子目录 README 明确声明已归档并迁移至新仓库 `ts-flake/lerobot-xlerobot`。
   - `embodied/so101_yaw_follower/` & `embodied/jetson/`：存放 6-DOF SO101 腕部偏航组件（v1/v2）与 Jetson Orin Nano 外壳的 STEP/3MF 模型与装配图。
2. **机器学习与扩散策略练习（`ml/`）**：包含 `diffusion_policy/`（`conditional_unet_1d.py` 完整定义了 `SinusoidalPosEmb` 与 `ConditionalUnet1D`，`diffusion_policy.py` 仅初始化了 `DiffusionPolicy` 骨架并附带 `square/ph/*.hdf5` 演示数据）以及 `fourier_features/`、`gymnasium/`、`img_transform/`、`norm_layer/` 等 Jupyter Notebook。
3. **仿真平台实验（`sim/`）**：包含 `genesis_home/robot.py`（调用 `genesis` GPU 后端加载 `newton_cradle_mj.xml` 步进 10000 步的最小示例）、`isaac_sim/robot/`（UR5e/UR10/UR10e MoveIt 配置与 `.devcontainer`）和 `robotwin/README.md`（将 `so101_yaw_long_parallel` 接入 RoboTwin2.0 的指南）。

### 项目流程

```mermaid
flowchart LR
    A["XLeVR Web UI / VR 控制器"] -->|"WebSocket"| B["vr_ws_server.py (XLeRobotVR)"]
    B --> C["teleoperate_vr.py (RobotProcessorPipeline)"]
    C -->|"RRKinematics + EMAJointAction"| D["XLeRobot / XLeRobotYaw 硬件接口"]
    E["sim/genesis_home & robotwin & isaac_sim"] -.->|"仿真与资产练习"| F["ml/diffusion_policy (ConditionalUnet1D)"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant Web as "XLeVR Web UI (vr_app.js)"
    participant WS as "vr_ws_server.py (XLeRobotVR)"
    participant CLI as "teleoperate_vr.py (main)"
    participant Pipe as "RobotProcessorPipeline (IK + EMA)"
    participant Bot as "XLeRobot (xlerobot.py)"

    Web->>WS: 通过 WebSocket 推送左右手柄位姿、grip 与 trigger 状态
    CLI->>Bot: 实例化 XLeRobot(robot_config)
    CLI->>WS: 实例化 XLeRobotVR(teleop_config)
    loop 按 teleop_config.fps 周期执行
        CLI->>WS: 读取当前 VR 位姿增量作为 RobotAction
        CLI->>Pipe: 调用 AnalyticalInverseKinematicsDeltaToJoints 与 EMAJointAction
        Pipe-->>CLI: 输出平滑并限幅后的关节目标指令
        CLI->>Bot: 下发关节目标并记录 Rerun 可视化数据
    end
```

图依据：`embodied/xlerobot/README.md`、`embodied/xlerobot/XLeVR/xlevr/inputs/vr_ws_server.py` 与 `embodied/xlerobot/software/examples/xlerobot/teleoperate_vr.py`。

## 工程实践

- **目录使用前分清成熟度**：`embodied/xlerobot/README.md` 需手动将 `software/` 目录复制到外部 `lerobot` 仓库对应路径，且维护者已标明该子项目归档迁移至 `ts-flake/lerobot-xlerobot`；`ml/diffusion_policy/diffusion_policy.py` 当前仅为 `__init__` 半成品代码（需 `diffusers==0.11.1`），不可直接作为完整训练入口运行。
- **硬件电机 ID 前置**：按 `embodied/xlerobot/README.md` 指引，运行 `XLeRobot-yaw` 前须先重配舵机 ID（左臂+头部 `1`–`9`，右臂+底盘 `1`–`10`）。

## 局限

- 本页是对固定提交 `8c41831` 的静态文件与源码核对，仓库根目录缺乏总览 `README.md`，且未实际执行 `teleoperate_vr.py`、`sim/genesis_home/robot.py` 或任何 Notebook。
- 各子目录成熟度与依赖异构（LeRobot、diffusers 0.11.1、Genesis、Isaac Sim、RoboTwin2.0），复现前需按具体子目录单独搭建运行环境并核对硬件/子模块许可。

## 关联页面

- [ai-benchmark-evaluation](../methods/ai-benchmark-evaluation.md)
- [engineering-simulation-workflow](../methods/engineering-simulation-workflow.md)

## 参考来源

- [上游 GitHub](https://github.com/ts-flake/d2lrobot)
- [embodied/xlerobot/README.md](https://github.com/ts-flake/d2lrobot/blob/8c41831845409876b35c2166aab390af1b5b77ec/embodied/xlerobot/README.md)
- [teleoperate_vr.py](https://github.com/ts-flake/d2lrobot/blob/8c41831845409876b35c2166aab390af1b5b77ec/embodied/xlerobot/software/examples/xlerobot/teleoperate_vr.py)
- [ml/diffusion_policy/conditional_unet_1d.py](https://github.com/ts-flake/d2lrobot/blob/8c41831845409876b35c2166aab390af1b5b77ec/ml/diffusion_policy/conditional_unet_1d.py)
- [sim/genesis_home/robot.py](https://github.com/ts-flake/d2lrobot/blob/8c41831845409876b35c2166aab390af1b5b77ec/sim/genesis_home/robot.py)
- [档案与版本信息](../../sources/repos/repo-ts-flake-d2lrobot.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
