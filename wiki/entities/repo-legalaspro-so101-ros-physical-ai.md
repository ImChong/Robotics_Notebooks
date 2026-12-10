---
type: entity
status: complete
project_id: repo-legalaspro-so101-ros-physical-ai
updated: '2026-12-10'
tags:
- repo
- github
summary: legalaspro/so101-ros-physical-ai 的仓库级技术解析；记录其基于 ROS 2 Jazzy、ros2_control、MoveIt 2、MCAP/LeRobot 转换与 ZMQ/gRPC 异步推理的 SO-101 全栈工具链。
code: https://github.com/legalaspro/so101-ros-physical-ai
repository_owner: legalaspro
original:
- ../../sources/repos/repo-legalaspro-so101-ros-physical-ai.md
sources:
- ../../sources/repos/repo-legalaspro-so101-ros-physical-ai.md
related:
- ../methods/robotic-manipulation-systems.md
- ../methods/robot-simulation-integration.md
---

# so101-ros-physical-ai 仓库详情 | legalaspro/so101-ros-physical-ai

## 一句话定义

`legalaspro/so101-ros-physical-ai` 是围绕低成本 SO-101 主从机械臂构建的 ROS 2 Jazzy 全栈模仿学习与控制软件栈，涵盖 Feetech 舵机 `ros2_control` 驱动、遥操作、MoveIt 2/Placo 运动控制、MCAP 数据采集转换与本地/远端 GPU 策略推理。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| ACT | Action Chunking with Transformers | `so101_inference` 支持端侧同步与异步推理的模仿学习动作分块策略 |
| VLA | Vision-Language-Action | 以 SmolVLA、$\pi_0$ 为代表的视觉-语言-动作策略，仓库支持通过异步服务器推理 |
| MCAP | Modular Container Format (Rosbag2 default) | `episode_recorder` 采集主从关节与相机话题后生成的持久化记录文件格式 |
| gRPC / ZMQ | gRPC Remote Procedure Call / ZeroMQ | `policy_server` 与机器人端 `async_inference_node` 之间传输观测与动作块的通信协议 |

## 为什么重要

在桌面级机械臂研究中，许多 LeRobot 演示脚本直接通过 Python 串口轮询舵机，难以接入标准 ROS 2 生态（TF 树、多相机时间同步、MoveIt 2 碰撞规划、Rerun 可视化与 MCAP 录包）。该仓库在保留 LeRobot 舵机标定与数据集兼容性的前提下，用 C++ `feetech_ros2_driver` + `ros2_control` 接管硬件接口，并将沉重的 VLA 推理通过 `policy_server` 卸载到远端 GPU，形成可直接用于工程化采集与实机部署的 ROS 2 参考栈。

## 核心机制与资料入口

核对 `README.md`、各功能包 `package.xml`/`setup.py` 与关键源码，整个闭环分为五个阶段：

1. **硬件抽象与主从遥操作（`so101_bringup`、`so101_description`、`so101_teleop`、`so101_kinematics`）**：依赖子模块 `feetech_ros2_driver` 驱动 STS3215 舵机；`so101_bringup/launch/teleop.launch.py` 拉起主从臂与 `forward_controller`/`trajectory_controller`；`so101_moveit_config` 提供 OMPL + KDL 规划，而 `so101_kinematics` 支持 Placo + Viser 3D 交互式逆解控制。
2. **键盘控制录制与 Rerun 可视化（`episode_recorder` & `scripts/`）**：`episode_recorder_node.cpp` 运行单线程 C++ `EpisodeRecorder` 节点将机械臂状态与 USB/RealSense 相机帧写入 MCAP rosbag，由 `teleop_episode_keyboard` 控制开始（`r`）、保存（`s`）与丢弃（`d`），并可通过 Pixi 下的 `so101_ros2_to_rerun.py` 与 `so101_episode_viewer_mcap.py` 实时或离线回放检查。
3. **数据集转换与训练（`rosbag_to_lerobot`）**：通过 `pixi run -e lerobot convert` 读取 `rosbag_to_lerobot/config/so101.yaml` 同步多相机图像与关节状态，输出 LeRobot v3.0 格式数据集（本地或推送至 Hugging Face Hub），随后由 `lerobot-train` 训练 ACT/SmolVLA 等策略。
4. **同步/异步策略推理（`so101_inference` & `policy_server`）**：`so101_bringup/launch/inference.launch.py` 启动从臂控制器、相机与 Rerun 桥接；同步节点 `lerobot_inference_node` 在本地跑 ACT/SmolVLA；异步节点 `async_inference_node` 将观测发往远端运行 `python -m policy_server.server --transport=grpc|zmq` 的 `PolicyServer`（内部调用 `InferenceEngine` 执行 LeRobot 模型推理），返回动作分块供本地执行。

### 项目流程

```mermaid
flowchart LR
    A["LeRobot 舵机标定与 EEPROM 配置"] --> B["ros2_control + feetech_ros2_driver"]
    B --> C["teleop.launch.py 主从遥操作"]
    C --> D["episode_recorder (MCAP rosbag) + Rerun"]
    D --> E["rosbag_to_lerobot 转为 LeRobot v3.0"]
    E --> F["lerobot-train 训练 ACT / SmolVLA"]
    F --> G["so101_inference (本地同步 / policy_server ZMQ-gRPC 异步)"]
    G --> B
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant Launch as "inference.launch.py"
    participant Arm as "follower ros2_control & Cameras"
    participant Node as "async_inference_node (so101_inference)"
    participant Srv as "policy_server.server (gRPC / ZMQ)"
    participant Eng as "InferenceEngine (LeRobot Policy)"

    Launch->>Arm: 包含 follower.launch.py 启动从臂硬件与相机驱动
    Node->>Srv: 建立 gRPC 或 ZMQ 客户端连接 (server_address)
    loop 按 fps (如 50 Hz) 控制循环
        Arm-->>Node: 发布关节状态与 camera1 / camera2 图像
        Node->>Srv: 发送当前观测帧与任务提示
        Srv->>Eng: 调用已加载的 ACT / SmolVLA / pi0 模型预测动作块
        Eng-->>Srv: 返回 action chunk
        Srv-->>Node: 回传动作序列
        Node->>Arm: 按 chunk_size_threshold 调度并发布控制器指令
    end
```

图依据：`so101_bringup/launch/inference.launch.py`、`so101_inference/setup.py`、`so101_inference/so101_inference/async_inference_node.py` 与 `policy_server/server.py`。

## 工程实践

- **实机安全前置（不可跳过）**：README 明确警告在用 ROS 2 遥控或下发指令前，必须先使用 LeRobot 工具完成主从臂舵机 ID 写入、EEPROM 参数配置与标定，并通过 `docs/assets/99-so101.rules.example` 配置固定 udev 软链接（`/dev/so101_leader`、`/dev/so101_follower`、`/dev/cam_wrist`、`/dev/cam_overhead`）。
- **环境分层**：ROS 2 核心功能包在 Ubuntu 24.04 + ROS 2 Jazzy 下通过 `git clone --recurse-submodules` 与 `colcon build --symlink-install` 构建；Rerun 桥接、MCAP 转 LeRobot 以及策略训练/推理则隔离在 `pixi.toml` 定义的 `default` 与 `lerobot` 环境中；`teleop.launch.py` 的 `hardware_type` 当前仅支持 `real` 与 `mock`（`mujoco` 标注为规划中、尚未支持）。

## 局限

- 本页是对固定提交 `58318c9` 的静态源码与配置核对，未在 ROS 2 Jazzy 与 Pixi 环境下执行 `colcon build`、MCAP 转换测试或连接 SO-101 实机运行策略。
- 仓库采用 `Apache-2.0` 协议，但实际使用的 LeRobot 预训练权重（如 SmolVLA、$\pi_0$）及子模块 `feetech_ros2_driver` 各自的许可协议与硬件固件约束需另行核对。

## 关联页面

- [robotic-manipulation-systems](../methods/robotic-manipulation-systems.md)
- [robot-simulation-integration](../methods/robot-simulation-integration.md)

## 参考来源

- [上游 GitHub](https://github.com/legalaspro/so101-ros-physical-ai)
- [核对的 README](https://github.com/legalaspro/so101-ros-physical-ai/blob/58318c905a2c61289fa907de85cb8473322fbe68/README.md)
- [inference.launch.py](https://github.com/legalaspro/so101-ros-physical-ai/blob/58318c905a2c61289fa907de85cb8473322fbe68/so101_bringup/launch/inference.launch.py)
- [policy_server/server.py](https://github.com/legalaspro/so101-ros-physical-ai/blob/58318c905a2c61289fa907de85cb8473322fbe68/policy_server/server.py)
- [episode_recorder_node.cpp](https://github.com/legalaspro/so101-ros-physical-ai/blob/58318c905a2c61289fa907de85cb8473322fbe68/episode_recorder/src/episode_recorder_node.cpp)
- [档案与版本信息](../../sources/repos/repo-legalaspro-so101-ros-physical-ai.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
