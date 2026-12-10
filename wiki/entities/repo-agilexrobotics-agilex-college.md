---
type: entity
status: complete
project_id: repo-agilexrobotics-agilex-college
updated: '2026-12-10'
tags:
- repo
- github
summary: agilexrobotics/Agilex-College 的独立仓库级详情；归纳松灵机器人 Piper/Nero 机械臂 ROS 控制、手机 IMU 遥操作与 Isaac Lab 仿真采集示例的模块结构、运行入口及静态核对边界。
code: https://github.com/agilexrobotics/Agilex-College
repository_owner: agilexrobotics
original:
- ../../sources/repos/repo-agilexrobotics-agilex-college.md
sources:
- ../../sources/repos/repo-agilexrobotics-agilex-college.md
related:
- ../methods/ai-benchmark-evaluation.md
- ../methods/engineering-simulation-workflow.md
---

# Agilex-College 仓库详情 | agilexrobotics/Agilex-College

## 一句话定义

`agilexrobotics/Agilex-College` 是松灵机器人（AgileX Robotics）官方维护的一站式开源示例与教程合集仓库，当前主要聚焦 Piper、Nero 机械臂及 LIMO 移动平台在 ROS、Isaac Sim/Isaac Lab 与 MuJoCo 中的遥操作、运动学、MoveIt 与强化学习应用。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| EKF | Extended Kalman Filter | 扩展卡尔曼滤波，用于手机 IMU 姿态解算（`EKFAHRS` 类） |
| AHRS | Attitude and Heading Reference System | 航姿参考系统，融合加速度计、陀螺仪与磁力计估计末端欧拉角 |
| URDF | Unified Robot Description Format | 统一机器人描述格式，用于 Piper/Nero 运动学与仿真模型导入 |
| PPO | Proximal Policy Optimization | 近端策略优化算法，在 Isaac Lab 示例中通过 SB3 进行策略训练 |
| SB3 | Stable-Baselines3 | 强化学习算法库，仓内 `train.py` 调用其 `PPO` 与 `Sb3VecEnvWrapper` |

## 为什么重要

该仓库将松灵商业硬件生态（Piper 六轴臂、Nero 七轴仿人臂与 LIMO 小车）的常见工程原型按任务独立拆分为“即用型”子目录，既包含面向真实硬件的 `piper_sdk` 控制脚本与 ROS1/ROS2 功能包，也覆盖 NVIDIA Isaac Sim 导入、Isaac Lab 数据采集与 RL 训练流水线，适合作为多场景硬件与仿真集成的参考索引。

## 核心机制与资料入口

仓库默认分支为 `master`，采用“主目录索引 + 分任务独立子工程”的组织方式，各子工程各自管理依赖与运行入口：

1. **Piper 硬件与 ROS1 应用（`piper/`）**：
   - `piper/mobilePhoneCtl/main.py`：基于 `asyncio` 与 `websockets` 在本地 `5000` 端口启动服务器接收手机端传感器 JSON 流，通过 `EKFAHRS`（状态向量为四元数与三轴陀螺仪零偏的 7 维扩展卡尔曼滤波）融合陀螺仪、加速度计与磁力计数据得到欧拉角姿态，再经 `piper_sdk.C_PiperInterface_V2.EndPoseCtrl` 驱动真实机械臂末端位姿。
   - `piper/cubeAndLineDet`、`piper/handpose_det` 与 `piper/piper_kinematics`：均为 ROS1 Catkin 功能包（`package.xml` format 2），依赖 `roscpp`/`rospy`、`cv_bridge`、`pcl_ros`、`tf`、`eigen` 与 `piper_msgs`，分别承担视觉方块/曲线识别、手势 6-DoF 遥操与逆运动学求解。
   - `piper/piper_moveit` 与 `piper/nero_moveit2`：分别面向 ROS1 与 ROS2 的 MoveIt 控制工程。
2. **Isaac Sim 与 Isaac Lab 仿真（`isaac_sim/`）**：
   - `isaac_sim/agx_arm_IsaacLab/IsaacLab_Data_Collection/`：以 `pyproject.toml` 注册 `agx_teleop` 扩展，内置 Piper/Nero/Revo2 的 URDF/Xacro 与 USD 资产。`scripts/tools/record_demos.py` 通过 `AppLauncher` 启动 Isaac Sim 后，结合 `create_teleop_device`（键盘、SpaceMouse、手柄或手部追踪）与 `ActionStateRecorderManagerCfg` 将遥操作轨迹导出为 HDF5 数据集；`scripts/sb3/train.py` 则借助 `@hydra_task_config` 与 `Sb3VecEnvWrapper` 调用 Stable-Baselines3 `PPO` 进行并行策略训练。
   - 配套文档同时说明如何基于外部 `isaac_so_arm101` 与 `agx_arm_urdf` 适配双臂 Nero 的 Isaac Lab 任务及在 Isaac Sim 中配置 ROS2 Camera Action Graph。
3. **移动底盘与 MuJoCo（`limo/`、`mujoco_demo/`）**：
   - `limo/RDA_planner/` 记录了在 Ubuntu 20.04 + ROS Noetic 环境下复现 `RDA_planner` 与 `rda_ros`（结合 `ir-sim` 与 Gazebo）的步骤；`mujoco_demo/` 提供 MuJoCo 模型路径配置提示。

### 项目流程

```mermaid
flowchart LR
    A["硬件/仿真入口选型"] --> B["Piper 实机控制 (piper/)"]
    A --> C["Isaac Lab 仿真与采集 (isaac_sim/)"]
    A --> D["LIMO 规划复现 (limo/RDA_planner)"]
    B --> B1["piper_sdk WebSocket 遥操 (mobilePhoneCtl)"]
    B --> B2["ROS1 Catkin 视觉与逆解包"]
    C --> C1["URDF/USD 资产加载 (agx_description)"]
    C --> C2["遥操录制 HDF5 (record_demos.py)"]
    C --> C3["SB3 PPO 训练 (train.py)"]
```

## 源码运行时序图

以下分别展示 `piper/mobilePhoneCtl/main.py` 手机陀螺仪遥操作入口与 `IsaacLab_Data_Collection/scripts/sb3/train.py` 强化学习训练入口的实际调用时序：

```mermaid
sequenceDiagram
    autonumber
    participant User as "开发者 / 手机端"
    participant MainPy as "piper/mobilePhoneCtl/main.py"
    participant EKF as "EKFAHRS (7维 EKF)"
    participant SDK as "C_PiperInterface_V2 (piper_sdk)"
    participant TrainPy as "sb3/train.py (AppLauncher)"
    participant SB3 as "Sb3VecEnvWrapper / PPO"

    User->>MainPy: 启动 python main.py
    MainPy->>SDK: ConnectPort() & EnablePiper() & MotionCtrl_2()
    MainPy->>SDK: EndPoseCtrl(initial_position)
    MainPy->>User: 开启 WebSocket 服务 (端口 5000)
    User->>MainPy: 推送 accelerometer/gyroscope/magnetometer JSON
    MainPy->>EKF: set_init() / predict(gyro, dt) & update(acc)
    EKF-->>MainPy: get_euler() 返回 roll, pitch, yaw
    MainPy->>SDK: EndPoseCtrl(*ctl) 发送目标末端位姿

    User->>TrainPy: 执行 train.py --task ... --num_envs ...
    TrainPy->>TrainPy: AppLauncher(args_cli) 启动仿真实例
    TrainPy->>SB3: @hydra_task_config 加载 env_cfg 与 agent_cfg
    TrainPy->>SB3: PPO("MlpPolicy", env) & model.learn()
```

> 图依据：`piper/mobilePhoneCtl/main.py`、`isaac_sim/agx_arm_IsaacLab/IsaacLab_Data_Collection/scripts/sb3/train.py` 与 `scripts/tools/record_demos.py` 源码。

## 工程实践

- **子工程独立配置**：ROS1 功能包（如 `cubeAndLineDet`、`handpose_det`、`piper_kinematics`）需放入 Catkin 工作空间并补齐 `piper_msgs` 依赖后编译；`IsaacLab_Data_Collection` 需先配置 Isaac Sim / Isaac Lab 环境再安装 `agx_teleop` 扩展包。
- **URDF 路径适配**：如 `Nero` Isaac Lab 文档所述，将 ROS 格式的 `package://agx_arm_description/...` 网格路径转换为相对路径（如 `../meshes/base_link.dae`），才可避免在脱离 ROS 包索引的 Isaac Sim/Isaac Lab 中加载失败。
- **许可边界核对**：根目录 `README.md` 声明仓内内容仅限个人学习与研究使用，商业应用需联系官方授权；同时部分子工程（如 `IsaacLab_Data_Collection/LICENSE` 与 `piper_kinematics/package.xml`）带有 BSD 类声明，实际复用前须按具体子目录条款核实。

## 局限

本文档是对上游提交 `c2688be41e` 的静态源码与文档结构核对，并非环境安装、实机运行或基准测试报告。尚未在本地编译 Catkin 功能包、连接 Piper 实机或启动 Isaac Sim 执行 `train.py` / `record_demos.py`；此外仓库根目录未设置统一开源许可证文件，商用前需向维护方确认授权范围。

## 关联页面

- [ai-benchmark-evaluation](../methods/ai-benchmark-evaluation.md)
- [engineering-simulation-workflow](../methods/engineering-simulation-workflow.md)

## 参考来源

- [上游 GitHub](https://github.com/agilexrobotics/Agilex-College)
- [核对的 README](https://github.com/agilexrobotics/Agilex-College/blob/c2688be41e1bc99a9addd555f237a16bc839d936/README.md)
- [手机遥操入口 main.py](https://github.com/agilexrobotics/Agilex-College/blob/c2688be41e1bc99a9addd555f237a16bc839d936/piper/mobilePhoneCtl/main.py)
- [Isaac Lab SB3 训练脚本 train.py](https://github.com/agilexrobotics/Agilex-College/blob/c2688be41e1bc99a9addd555f237a16bc839d936/isaac_sim/agx_arm_IsaacLab/IsaacLab_Data_Collection/scripts/sb3/train.py)
- [Isaac Lab 数据采集脚本 record_demos.py](https://github.com/agilexrobotics/Agilex-College/blob/c2688be41e1bc99a9addd555f237a16bc839d936/isaac_sim/agx_arm_IsaacLab/IsaacLab_Data_Collection/scripts/tools/record_demos.py)
- [档案与版本信息](../../sources/repos/repo-agilexrobotics-agilex-college.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
