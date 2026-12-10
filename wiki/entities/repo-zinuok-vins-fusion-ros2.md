---
type: entity
status: complete
project_id: repo-zinuok-vins-fusion-ros2
updated: '2026-12-10'
tags:
- repo
- github
summary: zinuok/VINS-Fusion-ROS2 的独立仓库级详情；梳理 VINS-Fusion 向 ROS2 Foxy 移植的四个 ament_cmake 包结构、多线程估计器与双目同步入口及依赖编译边界。
code: https://github.com/zinuok/VINS-Fusion-ROS2
repository_owner: zinuok
original:
- ../../sources/repos/repo-zinuok-vins-fusion-ros2.md
sources:
- ../../sources/repos/repo-zinuok-vins-fusion-ros2.md
related:
- ../methods/robot-state-estimation-workflow.md
- ../methods/lidar-odometry-fusion.md
---

# VINS-Fusion-ROS2 仓库详情 | zinuok/VINS-Fusion-ROS2

## 一句话定义

`zinuok/VINS-Fusion-ROS2` 是将经典视觉惯性里程计与全局位姿融合框架 VINS-Fusion（单目/双目 + IMU + 回环 + GPS）移植到 ROS 2（目标 ROS2 Foxy / Ubuntu 20.04）的开源功能包集合。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| VIO | Visual-Inertial Odometry | 视觉惯性里程计，融合相机特征跟踪与 IMU 预积分估计连续位姿 |
| QoS | Quality of Service | ROS 2 通信服务质量策略，`rosNodeTest.cpp` 对图像和 IMU 订阅采用 `SensorDataQoS()` |
| DBoW2 | Distributed Bag of Words 2 | 视觉词袋库，`loop_fusion` 用于闭环检测与重定位 |
| GPS | Global Positioning System | 全球定位系统，`global_fusion` 将 `/gps` 经纬度与 VIO 局部里程计做全局位姿图优化 |

## 为什么重要

原版 `HKUST-Aerial-Robotics/VINS-Fusion` 基于 ROS 1 Catkin 构建，而大量现代机器人（如基于 ROS 2 Foxy/Humble 的无人机、四足与移动平台）已转向 `rclcpp` 与 `colcon` 工作流。该仓库完成了核心通信接口、QoS 策略、`cv_bridge` 与 `launch.py` 的 ROS 2 移植，并整合了社区 GPU 光流加速开关，是 ROS 2 生态中使用 VINS-Fusion 的常见起点。

## 核心机制与资料入口

仓库默认分支为 `main`，沿用 GPL-3.0 协议，由四个 `ament_cmake` 功能包组成：

1. **`camera_models`**：移植自 camodocal 的相机内参与畸变模型库（支持 Pinhole、Equidistant/Kannala-Brandt、CataCamera、Scaramuzza 等）。
2. **`vins`（核心 VIO 节点与估计器）**：
   - 入口 `vins/src/rosNodeTest.cpp` 创建 `vins_estimator` 节点，读取 YAML 配置后调用 `estimator.setParameter()`（开启 `MULTIPLE_THREAD` 时启动 `Estimator::processMeasurements` 后端优化线程）。
   - 订阅 `IMU_TOPIC`、`IMAGE0_TOPIC`、可选 `IMAGE1_TOPIC` 及传感器在线切换话题（`/vins_restart`、`/vins_imu_switch`、`/vins_cam_switch`）；独立的 `sync_process()` 线程以 `0.003s` 时间容差配对双目图像并丢弃滞后帧以保障实时性，然后调用 `estimator.inputImage()`（内部通过 `featureTracker.trackImage()` 提取特征并送入 Ceres 滑窗优化）。
   - 启动方式支持 `ros2 run vins vins_node <config_yaml>` 或 `ros2 launch vins euroc.launch.py`。
3. **`loop_fusion`**：基于 DBoW2 进行关键帧回环检测与 4-DoF/6-DoF 位姿图校正。
4. **`global_fusion`**：`globalOptNode.cpp` 实例化 `GlobalOptimization`，订阅 `/vins_estimator/odometry` 与 `/gps`（`sensor_msgs/msg/NavSatFix`，以 10ms 容差时间对齐），结合 GeographicLib 输出全局里程计 `global_odometry` 与轨迹 `global_path`。

### 多模块融合流程

```mermaid
flowchart LR
    A["双目/单目图像 + IMU (SensorDataQoS)"] --> B["rosNodeTest (sync_process 3ms 时间同步)"]
    B --> C["Estimator (FeatureTracker + Ceres 滑窗 VIO)"]
    C --> D["发布 /vins_estimator/odometry & 关键帧"]
    D --> E["loop_fusion (DBoW2 回环矫正)"]
    D --> F["global_fusion (/gps 对齐 + GeographicLib 全局优化)"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant Launch as "euroc.launch.py / ros2 run"
    participant Node as "rosNodeTest.cpp (vins_estimator)"
    participant Sync as "sync_process 线程"
    participant Est as "Estimator (estimator.cpp)"
    participant Global as "globalOptNode.cpp"

    Launch->>Node: 传入 config_path 启动 vins_node
    Node->>Est: readParameters() & estimator.setParameter()
    Node->>Node: 创建 sub_imu / sub_img0 / sub_img1 (MultiThreadedExecutor)
    par IMU 高频输入
        Node->>Est: imu_callback -> estimator.inputIMU(t, acc, gyr)
    and 相机帧同步与 VIO
        Sync->>Est: 3ms 容差匹配双目帧 -> estimator.inputImage(time, img0, img1)
        Est->>Est: featureTracker.trackImage() & 后端 Ceres 滑窗求解
        Est-->>Global: 发布 /vins_estimator/odometry
    end
    Global->>Global: vio_callback() 匹配 10ms 容差 /gps 并输出 global_odometry
```

> 图依据：`vins/launch/euroc.launch.py`、`vins/src/rosNodeTest.cpp`、`vins/src/estimator/estimator.cpp` 与 `global_fusion/src/globalOptNode.cpp` 源码。

## 工程实践

- **GPU/CPU 光流开关与依赖版本**：README 指定环境为 Ubuntu 20.04 + ROS2 Foxy + OpenCV 3.4.1（含 CUDA & contrib）+ Ceres Solver 2.1.0 + Eigen 3.3.9；若无需 CUDA 仅用 CPU，须按 README 提示注释 `vins/src/featureTracker/feature_tracker.h` 中的 `#define GPU_MODE 1`（否则会强依赖 OpenCV CUDA）。
- **ROS 1 Bag 转换与路径硬编码提示**：ROS 2 无法直接回放 ROS 1 `.bag`，需先用 `rosbags-convert` 转换格式；另核对 `globalOptNode.cpp` 可见其结果输出硬编码了 `/home/tony-ws1/output/vio_global.csv`（并注意 `docker/run.sh` 仍沿用上游 ROS 1 容器脚本），实际部署前应按本地路径和目标 ROS 2 发行版调整。

## 局限

本文档是对上游提交 `72023bc5d2` 的静态源码与配置文件核对，并非 ROS 2 `colcon build` 编译或 EuRoC/实机轨迹精度测试报告。未在本地安装 ROS 2 Foxy + Ceres 2.1.0 编译运行；此外仓库 README 亦提示 RViz 配置保存存在已知问题。

## 关联页面

- [robot-state-estimation-workflow](../methods/robot-state-estimation-workflow.md)
- [lidar-odometry-fusion](../methods/lidar-odometry-fusion.md)

## 参考来源

- [上游 GitHub](https://github.com/zinuok/VINS-Fusion-ROS2)
- [核对的 README](https://github.com/zinuok/VINS-Fusion-ROS2/blob/72023bc5d2abb14faa4c02a5c040d84f996b587a/README.md)
- [ROS 2 节点入口 rosNodeTest.cpp](https://github.com/zinuok/VINS-Fusion-ROS2/blob/72023bc5d2abb14faa4c02a5c040d84f996b587a/vins/src/rosNodeTest.cpp)
- [EuRoC 启动文件 euroc.launch.py](https://github.com/zinuok/VINS-Fusion-ROS2/blob/72023bc5d2abb14faa4c02a5c040d84f996b587a/vins/launch/euroc.launch.py)
- [全局融合节点 globalOptNode.cpp](https://github.com/zinuok/VINS-Fusion-ROS2/blob/72023bc5d2abb14faa4c02a5c040d84f996b587a/global_fusion/src/globalOptNode.cpp)
- [档案与版本信息](../../sources/repos/repo-zinuok-vins-fusion-ros2.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
