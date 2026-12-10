---
type: entity
status: complete
project_id: repo-zang09-orb-slam3-ros2
updated: '2026-12-10'
tags:
- repo
- github
summary: zang09/ORB_SLAM3_ROS2 的独立仓库级详情；基于 `ament_cmake` 与 `rclcpp` 封装 `ORB_SLAM3` 为 ROS 2 节点（支持 mono/rgbd/stereo/stereo-inertial），梳理节点订阅回调、IMU 同步线程与编译配置要点。
code: https://github.com/zang09/ORB_SLAM3_ROS2
repository_owner: zang09
original:
- ../../sources/repos/repo-zang09-orb-slam3-ros2.md
sources:
- ../../sources/repos/repo-zang09-orb-slam3-ros2.md
related:
- ../methods/robot-state-estimation-workflow.md
- ../methods/lidar-odometry-fusion.md
---

# ORB_SLAM3_ROS2 仓库详情 | zang09/ORB_SLAM3_ROS2

## 一句话定义

`zang09/ORB_SLAM3_ROS2` 是面向 `ORB_SLAM3` 视觉与视觉惯性 SLAM 库的 ROS 2（`rclcpp` / `ament_cmake`）C++ 封装包，编译提供单目、RGB-D、双目与双目惯性四种运行节点以及常见数据集和传感器的标定 YAML 模板。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| SLAM | Simultaneous Localization and Mapping | 基于相机与可选 IMU 实时估计载体位姿并构建环境地图的模块 |
| ROS 2 | Robot Operating System 2 | 本仓库使用的分布式机器人中间件（测试基于 Foxy 与 `rclcpp`） |
| IMU | Inertial Measurement Unit | `stereo-inertial` 节点订阅 `/imu` 话题融合的加速度计与陀螺仪测量 |
| CLAHE | Contrast Limited Adaptive Histogram Equalization | `StereoInertialNode` 可选开启（`BOOL_EQUALIZE`）的图像对比度均衡预处理 |

## 为什么重要

官方 `ORB_SLAM3` 默认提供 ROS 1 示例而缺少原生 ROS 2 节点。`zang09/ORB_SLAM3_ROS2` 在 `curryc/ros2_orbslam3` 基础上补齐了 `stereo-inertial` 双目惯性封装与 `colcon build` 构建脚本，是 ROS 2 生态中较早被广泛引用的 `ORB_SLAM3` 移植入口之一，适合需要快速接入双目/VIO 话题回放或实机传感器的工程对照。

## 核心机制与资料入口

根据提交 `00c54335` 下的 `CMakeLists.txt`、`package.xml` 与各模式源码，仓库职责集中在传感器消息适配、时间同步与 `ORB_SLAM3::System` 调度：

1. **四种可执行节点（`CMakeLists.txt`）**：
   - `mono`（`src/monocular/mono.cpp`）：构造 `ORB_SLAM3::System(..., MONOCULAR)`，由 `MonocularSlamNode` 订阅 `"camera"` 话题，在 `GrabImage` 中经 `cv_bridge::toCvCopy` 后调用 `TrackMonocular`。
   - `rgbd`（`src/rgbd/rgbd.cpp`）：构造 `RGBD` 系统，由 `RgbdSlamNode` 通过 `message_filters::Synchronizer<ApproximateTime>` 近似时间同步 `"camera/rgb"` 与 `"camera/depth"`，在 `GrabRGBD` 中调用 `TrackRGBD`。
   - `stereo`（`src/stereo/stereo.cpp`）：构造 `STEREO` 系统，`StereoSlamNode` 接收左右目图像并根据参数决定是否执行双目去畸变校正。
   - `stereo-inertial`（`src/stereo-inertial/stereo-inertial.cpp`）：构造 `IMU_STEREO` 系统，`StereoInertialNode` 订阅 `"imu"`、`"camera/left"` 与 `"camera/right"` 并存入互斥锁保护队列，由独立线程 `SyncWithImu()` 按 0.01s 容差对齐左右图像与时间窗口内的 IMU 点，可选执行 CLAHE 与 `cv::remap` 去畸变校正，再调用 `SLAM_->TrackStereo(imLeft, imRight, tImLeft, vImuMeas)`。
2. **生命周期与轨迹保存**：节点析构函数中统一调用 `m_SLAM->Shutdown()` 与 `SaveKeyFrameTrajectoryTUM("KeyFrameTrajectory.txt")` 输出关键帧轨迹。
3. **配置与标定资源（`config/`）**：包含 `monocular/`、`monocular-inertial/`、`rgb-d/`、`rgb-d-inertial/` 与 `stereo-inertial/` 目录下的 EuRoC、KITTI、TUM-VI 及 RealSense D435i/T265 YAML 配置文件（注：`CMakeLists.txt` 中 `vocabulary` 与 `launch` 的 `install(DIRECTORY ...)` 行目前被注释）。

### 项目流程

```mermaid
flowchart LR
    A["ROS 2 传感器话题 (camera / rgb / depth / left / right / imu)"] --> B["节点队列与时间同步 (ApproximateTime / SyncWithImu)"]
    B --> C["图像预处理 (cv_bridge / CLAHE / cv::remap)"]
    C --> D["外部 ORB_SLAM3::System (TrackMonocular / TrackRGBD / TrackStereo)"]
    D --> E["Pangolin 可视化窗口与 KeyFrameTrajectory.txt 导出"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    actor User as "用户 (ros2 run orbslam3)"
    participant Main as "节点入口 (stereo-inertial.cpp / mono.cpp)"
    participant Node as "StereoInertialNode (stereo-inertial-node.cpp)"
    participant Sync as "SyncWithImu 后台线程"
    participant SLAM as "外部 ORB_SLAM3::System"

    User->>Main: "传入词典路径、YAML 配置、do_rectify 与 [do_equalize]"
    Main->>SLAM: "构造 ORB_SLAM3::System(IMU_STEREO)"
    Main->>Node: "实例化 StereoInertialNode 并创建 imu / camera/left / camera/right 订阅"
    Node->>Sync: "启动 std::thread(&StereoInertialNode::SyncWithImu)"
    loop "消息到达与异步消费"
        Node->>Node: "GrabImu / GrabImageLeft / GrabImageRight 写入加锁队列"
        Sync->>Sync: "按 maxTimeDiff=0.01 对齐左右图并收集区间内 IMU::Point"
        Sync->>Sync: "可选执行 clahe_->apply 与 cv::remap"
        Sync->>SLAM: "调用 SLAM_->TrackStereo(imLeft, imRight, tImLeft, vImuMeas)"
    end
    User->>Main: "终止节点触发析构"
    Node->>SLAM: "调用 SLAM_->Shutdown() 并导出 KeyFrameTrajectory.txt"
```

图依据：`CMakeLists.txt`、`src/monocular/mono.cpp`、`src/monocular/monocular-slam-node.cpp`、`src/rgbd/rgbd-slam-node.cpp`、`src/stereo/stereo.cpp`、`src/stereo-inertial/stereo-inertial.cpp`、`src/stereo-inertial/stereo-inertial-node.cpp`。

## 工程实践

- **硬编码路径与环境耦合**：`CMakeLists.txt` 第 5 行硬编码了 `set(ENV{PYTHONPATH} "/opt/ros/foxy/lib/python3.8/site-packages/")`，且 `CMakeModules/FindORB_SLAM3.cmake` 需按本机修改 `ORB_SLAM3` 源码与库路径；README 亦提示作者测试环境为 Ubuntu 20.04、ROS 2 Foxy 与 OpenCV 4.2.0，迁移到 Humble/Jazzy 或新版本 OpenCV/Sophus 时往往需要相应补丁。
- **外部依赖仓与 ROS 1 Bag 回放**：README 指明需先编译 `zang09/ORB-SLAM3-STEREO-FIXED` 并安装 `Sophus`、`Pangolin`、`ros-$ROS_DISTRO-vision-opencv` 与 `ros-$ROS_DISTRO-message-filters`；回放 ROS 1 `.bag` 文件时文档采用 `ros1_bridge dynamic_bridge` 并重映射 `/cam0/image_raw`、`/cam1/image_raw` 与 `/imu0`。
- **许可协议边界**：本封装包未在根目录附带 `LICENSE` 文件，`package.xml` 标注为 `MIT`；但因其直接 `#include "System.h"` 并链接外部 GPLv3 协议的 `ORB_SLAM3` 库，整体二进制分发的开源传染性仍受 `ORB_SLAM3` 许可约束。

## 局限

本文档是对提交 `00c54335`（完整哈希 `00c54335ccc010d74c1e24e336aa817604124947`）的静态核对记录，而非编译或精度验证报告；本次核对未在 ROS 2 工作空间中实际执行 `colcon build`、链接 `ORB_SLAM3` 或回放 EuRoC 数据集，亦不构成法律层面的许可审计结论。

## 关联页面

- [robot-state-estimation-workflow](../methods/robot-state-estimation-workflow.md)
- [lidar-odometry-fusion](../methods/lidar-odometry-fusion.md)

## 参考来源

- [上游 GitHub](https://github.com/zang09/ORB_SLAM3_ROS2)
- [核对的 README](https://github.com/zang09/ORB_SLAM3_ROS2/blob/00c54335ccc010d74c1e24e336aa817604124947/README.md)
- [CMakeLists.txt](https://github.com/zang09/ORB_SLAM3_ROS2/blob/00c54335ccc010d74c1e24e336aa817604124947/CMakeLists.txt)
- [src/stereo-inertial/stereo-inertial-node.cpp](https://github.com/zang09/ORB_SLAM3_ROS2/blob/00c54335ccc010d74c1e24e336aa817604124947/src/stereo-inertial/stereo-inertial-node.cpp)
- [src/rgbd/rgbd-slam-node.cpp](https://github.com/zang09/ORB_SLAM3_ROS2/blob/00c54335ccc010d74c1e24e336aa817604124947/src/rgbd/rgbd-slam-node.cpp)
- [档案与版本信息](../../sources/repos/repo-zang09-orb-slam3-ros2.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
