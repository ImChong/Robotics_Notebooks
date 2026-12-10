---
type: entity
status: complete
project_id: repo-monemati-px4-ros2-gazebo-yolov8
updated: '2026-12-10'
tags:
- repo
- github
summary: monemati/PX4-ROS2-Gazebo-YOLOv8 的独立仓库级详情；集成 PX4 SITL、Gazebo Garden、ROS 2 Humble、MAVSDK 云台控制与 YOLOv8 检测的无人机仿真工程。
code: https://github.com/monemati/PX4-ROS2-Gazebo-YOLOv8
repository_owner: monemati
original:
- ../../sources/repos/repo-monemati-px4-ros2-gazebo-yolov8.md
sources:
- ../../sources/repos/repo-monemati-px4-ros2-gazebo-yolov8.md
related:
- ../methods/robot-navigation-workflow.md
- ../methods/trajectory-optimization.md
---

# PX4-ROS2-Gazebo-YOLOv8 仓库详情 | monemati/PX4-ROS2-Gazebo-YOLOv8

## 一句话定义

`monemati/PX4-ROS2-Gazebo-YOLOv8` 是将 PX4 SITL 飞控、Gazebo Garden 物理仿真、ROS 2 Humble 图像桥接与 YOLOv8 目标检测集成在单一 Docker + `tmuxinator` 环境中的无人机空中感知演示工程。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| SITL | Software-In-The-Loop | `px4_sitl` 在仿真宿主机运行的 PX4 软件在环飞控 |
| DDS | Data Distribution Service | Micro XRCE-DDS Agent 连接 PX4 与 ROS 2 话题的通信层 |
| SDF | Simulation Description Format | `setup_gimbal.py` 与 `worlds/default_docker.sdf` 修改的场景与模型描述 |
| UAV | Unmanned Aerial Vehicle | 搭载双轴云台相机的 `x500_depth` 四旋翼仿真载体 |

## 为什么重要

在无人机视觉跟踪与空中目标检测仿真中，同时配齐 PX4-Autopilot、Micro XRCE-DDS、Gazebo Garden 桥接、云台控制与深度学习推理环境通常需要繁琐的版本对齐。该仓库用可复现的 `Dockerfile` 和 `px4_ros2_gazebo.yml` 编排脚本给出端到端开箱基准，将飞控手动控制、云台关节调节与机载视觉检测拆分为可独立观测的进程窗格。

## 核心机制与资料入口

仓库围绕 Docker 容器构建与 6 窗格并行运行编排展开：

1. **云台改装与场景注入（`Dockerfile`、`setup_gimbal.py`、`worlds/`）**：`Dockerfile` 基于 `osrf/ros:humble-desktop-full` 编译 `PX4-Autopilot`、`Micro-XRCE-DDS-Agent` 及两个 ROS 2 工作空间（`ws_sensor_combined`、`ws_offboard_control`），随后运行 `setup_gimbal.py` 修改 `x500_depth/model.sdf`，移除固定 `CameraJoint` 并插入 `gimbal_yaw_joint` 与 `gimbal_pitch_joint` 关节及控制插件，使相机默认下倾 45°（`0.7854 rad`）并响应 `/gimbal/cmd_pitch`、`/gimbal/cmd_yaw` 话题。
2. **多进程仿真编排（`px4_ros2_gazebo.yml`）**：启动 `tmuxinator` 会话，按延迟顺序拉起 MicroXRCEAgent（UDP 8888）、PX4 SITL（`x500_depth`）、`ros_gz_bridge parameter_bridge`（将 Gazebo 图像桥接为 ROS 2 `/camera`）、`uav_camera_det.py`、`move_car.py` 与 `keyboard-mavsdk-test.py`。
3. **机载检测与控制脚本**：`uav_camera_det.py` 定义 ROS 2 `ImageSubscriber` 节点，通过 `CvBridge` 转换图像后调用 `YOLO('yolov8m.pt')` 检测人（`0`）与汽车（`2`）并用 OpenCV 窗口显示；`move_car.py` 以 10 Hz 调用 `gz service` 让 `hatchback_blue_1` 车辆绕圆行驶；`keyboard-mavsdk-test.py` 结合 `KeyPressModule` 通过 MAVSDK 起飞/降落/遥控飞行并调用 `gz topic` 调节云台俯仰偏航。

### 项目流程

```mermaid
flowchart LR
    A["Dockerfile 构建 PX4 SITL + ROS 2 Humble + setup_gimbal.py 云台注入"] --> B["px4_ros2_gazebo.yml 启动 6 窗格仿真"]
    B --> C["PX4 SITL + Gazebo Garden (x500_depth 与绕圈车辆)"]
    C --> D["ros_gz_bridge 桥接机载相机至 /camera"]
    D --> E["uav_camera_det.py 运行 YOLOv8m 实时检测"]
    F["keyboard-mavsdk-test.py 键盘输入"] --> C
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant Tmux as "tmuxinator (px4_ros2_gazebo.yml)"
    participant Sim as "PX4 SITL / Gazebo Garden"
    participant Bridge as "ros_gz_bridge (/camera)"
    participant Det as "uav_camera_det.py (ImageSubscriber)"
    participant Ctrl as "keyboard-mavsdk-test.py"

    Tmux->>Sim: "启动 MicroXRCEAgent、PX4 SITL 与 move_car.py"
    Tmux->>Bridge: "桥接 x500_depth IMX214 图像至 ROS 2 /camera"
    loop "实时视觉检测"
        Sim->>Bridge: "发布 gz.msgs.Image 相机帧"
        Bridge->>Det: "触发 listener_callback()"
        Det->>Det: "YOLO('yolov8m.pt').predict(classes=[0, 2]) 并渲染框"
    end
    loop "键盘飞行与云台控制"
        Ctrl->>Sim: "MAVSDK 发送解锁/降落/姿态指令及 gz topic 云台角"
    end
```

> 图依据：`px4_ros2_gazebo.yml`、`setup_gimbal.py`、`uav_camera_det.py`、`move_car.py` 与 `keyboard-mavsdk-test.py`。

## 工程实践

- **GUI 与 GPU 透传依赖**：`README.md` 与 `How_to_run.md` 均通过 `xhost +local:docker`、`--gpus all` 与 X11 挂载启动容器以支持 Gazebo Garden 与 OpenCV 窗口渲染；`Dockerfile` 中为无 GPU 环境保留了 CPU 版 PyTorch 注释行。
- **依赖版本细节**：`Dockerfile` 安装 `mavsdk`、`ultralytics`、`ros-humble-ros-gzgarden` 并显式执行 `pip3 uninstall -y numpy` 处理 NumPy 1.x/2.x 兼容问题；`uav_camera_det.py` 首次运行需要拉取或本地具备 `yolov8m.pt` 权重。
- **无许可证声明**：仓库未提供顶层 `LICENSE` 文件，且内含第三方模型资产与引用自 AutomaticAddison 的 ROS 2 订阅模板代码，商用或再分发前须确认许可来源。

## 局限

本文档仅在固定提交 `1cdb633` 对 `Dockerfile`、编排配置与 Python 脚本进行静态核对，未实际构建 Docker 镜像或拉取预构建镜像运行 PX4 SITL、Gazebo Garden 与 YOLOv8 推理；仿真环境下的键盘控制与开环车辆轨迹不能替代真机飞控抗扰与安全验证。

## 关联页面

- [robot-navigation-workflow](../methods/robot-navigation-workflow.md)
- [trajectory-optimization](../methods/trajectory-optimization.md)

## 参考来源

- [上游 GitHub](https://github.com/monemati/PX4-ROS2-Gazebo-YOLOv8)
- [核对的 README](https://github.com/monemati/PX4-ROS2-Gazebo-YOLOv8/blob/1cdb63380f79ac32a7d110e91aa5b6c3344c5050/README.md)
- [容器构建文件 Dockerfile](https://github.com/monemati/PX4-ROS2-Gazebo-YOLOv8/blob/1cdb63380f79ac32a7d110e91aa5b6c3344c5050/Dockerfile)
- [会话编排 px4_ros2_gazebo.yml](https://github.com/monemati/PX4-ROS2-Gazebo-YOLOv8/blob/1cdb63380f79ac32a7d110e91aa5b6c3344c5050/px4_ros2_gazebo.yml)
- [YOLOv8 检测节点 uav_camera_det.py](https://github.com/monemati/PX4-ROS2-Gazebo-YOLOv8/blob/1cdb63380f79ac32a7d110e91aa5b6c3344c5050/uav_camera_det.py)
- [云台注入脚本 setup_gimbal.py](https://github.com/monemati/PX4-ROS2-Gazebo-YOLOv8/blob/1cdb63380f79ac32a7d110e91aa5b6c3344c5050/setup_gimbal.py)
- [档案与版本信息](../../sources/repos/repo-monemati-px4-ros2-gazebo-yolov8.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
