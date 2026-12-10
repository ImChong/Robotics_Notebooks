---
type: entity
status: complete
project_id: repo-cc19245-lvi-sam-easyused
updated: '2026-12-10'
tags:
- repo
- github
summary: Cc19245/LVI-SAM-Easyused 的独立仓库级详情；面向多数据集适配重构外参和 IMU 轴向配置的 ROS1 LVI-SAM 紧耦合 SLAM 工程改造版。
code: https://github.com/Cc19245/LVI-SAM-Easyused
repository_owner: Cc19245
original:
- ../../sources/repos/repo-cc19245-lvi-sam-easyused.md
sources:
- ../../sources/repos/repo-cc19245-lvi-sam-easyused.md
related:
- ../methods/robot-state-estimation-workflow.md
- ../methods/lidar-odometry-fusion.md
---

# LVI-SAM-Easyused 仓库详情 | Cc19245/LVI-SAM-Easyused

## 一句话定义

`Cc19245/LVI-SAM-Easyused` 是在原版 LVI-SAM 上重构外参表征与 IMU 欧拉角轴向配置的 ROS1（Catkin）多传感器 SLAM 工程仓库，旨在无需修改算法核心即可快速部署至各类第三方数据集与自采设备。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| SLAM | Simultaneous Localization and Mapping | 同步定位与建图，本库实现激光-视觉-惯导紧耦合定位建图 |
| VIO | Visual-Inertial Odometry | 视觉惯导里程计子系统（由特征跟踪、非线性优化与闭环节点组成） |
| LIO | LiDAR-Inertial Odometry | 激光惯导里程计子系统（由点云投影、特征提取、预积分与地图优化组成） |
| IMU | Inertial Measurement Unit | 惯性测量单元，本库显式配置其与相机/激光雷的外参及欧拉角旋向 |

## 为什么重要

原版 LVI-SAM 代码中将传感器外参、官方手持设备的非标准 IMU 坐标系及坐标系逆变换耦合在源码各处，迁移至 KITTI、M2DGR 或自研采集平台时极易出现尺度/重力对齐失效。`Cc19245/LVI-SAM-Easyused` 不改动 LVI-SAM 核心算法，仅将外参统一为直观的 `T_imu_camera` 与 `T_imu_lidar` 定义，并补充了 `yawAxis`/`pitchAxis`/`rollAxis` 配置与多套主流公开数据集 launch/yaml 参数模板，大幅降低了复现和二次开发门槛。

## 核心机制与资料入口

- **编译切换开关与节点组成（`CMakeLists.txt`）**：包名为 `lvi_sam`，在 CMake 中通过 `add_definitions(-DIF_OFFICIAL=0)` 控制是否启用本仓库修改版外参逻辑（设为 `1` 则回退原版官方行为）。构建产物包含 3 个视觉子系统可执行文件（`lvi_sam_visual_feature`、`lvi_sam_visual_odometry`、`lvi_sam_visual_loop`）与 4 个激光子系统可执行文件（`lvi_sam_imuPreintegration`、`lvi_sam_imageProjection`、`lvi_sam_featureExtraction`、`lvi_sam_mapOptmization`），并定义自定义消息 `msg/cloud_info.msg`。
- **外参统一与辅助初始化（`estimator_node.cpp`）**：在视觉估计节点 `vins` 中，当 `IF_OFFICIAL == 0` 时，节点依据配置文件计算 `t_lidar_imu = -R_imu_lidar.transpose() * t_imu_lidar` 与旋转矩阵 `R_imu_lidar.transpose()` 传入 `odometryRegister`，用于在 VIO 初始化阶段订阅 `odometry/imu` 辅助对齐，初始化完成后即可独立运行。
- **传感器参数配置（`launch/*.launch` 与 `config/*.yaml`）**：`params_camera.yaml` 配置 `extrinsicRotation`/`extrinsicTranslation`（即 VINS-Mono 同款的 `T_imu_camera`）；`params_lidar.yaml` 配置 `T_imu_lidar` 与 IMU 自带欧拉角正方向轴（通用 IMU 设为 `"+z"`、`"+y"`、`"+x"`，而官方设备数据集特殊为 `"-z"`、`"+x"`、`"+y"`）。同时提供 `M2DGR.launch`、`UrbanNavDataset.launch`、`KITTI.launch`、`backbag.launch`、`KAIST.launch` 等数据集专属配置，以及 `doc/kaist-help` 下的 KAIST 点云 `ring`/`time` 恢复工具。

### 项目流程

```mermaid
flowchart LR
  YAML["YAML 参数配置<br/>(T_imu_camera / T_imu_lidar / IMU 轴向)"] --> LAUNCH["roslaunch 启动<br/>(run.launch 或数据集专用 launch)"]
  LAUNCH --> LIO["LIO 子系统 4 节点<br/>(投影/特征/地图优化/IMU预积分)"]
  LAUNCH --> VIO["VIO 子系统 3 节点<br/>(特征跟踪/视觉估计/视觉回环)"]
  LIO -->|"odometry/imu 辅助初始化"| VIO
  VIO --> OUT["发布里程计、点云与 TF"]
  LIO --> OUT
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant Launch as "launch/run.launch"
  participant ImgConv as "image_transport republish"
  participant LIO as "lvi_sam LIO 节点组"
  participant EstNode as "estimator_node.cpp (vins)"
  participant Est as "Estimator (estimator.cpp)"
  Launch->>ImgConv: "解压 /camera/image_raw"
  Launch->>LIO: "启动激光预处理与 imuPreintegration"
  Launch->>EstNode: "readParameters() 与 estimator.setParameter()"
  EstNode->>EstNode: "IF_OFFICIAL=0 时构造 odometryRegister(R_imu_lidar^T, t_lidar_imu)"
  EstNode->>EstNode: "启动 process() 线程并 ros::MultiThreadedSpinner(4)"
  ImgConv-->>EstNode: "feature_callback 接收视觉特征点云"
  LIO-->>EstNode: "odom_callback 接收 odometry/imu"
  loop "测量同步滑窗处理"
    EstNode->>EstNode: "getMeasurements() 对齐 IMU 与图像帧"
    EstNode->>Est: "processIMU() 执行预积分"
    EstNode->>Est: "processImage(image, initialization_info) 优化求解"
    EstNode->>EstNode: "pubOdometry / pubTF / pubPointCloud"
  end
```

*图依据：基于 `CMakeLists.txt`、`launch/run.launch`、`src/visual_odometry/visual_estimator/estimator.h` 与 `src/visual_odometry/visual_estimator/estimator_node.cpp` 源码整理。*

## 工程实践

- **编译与依赖**：基于 C++11 与 Catkin 构建，要求安装 PCL、OpenCV、Ceres、GTSAM、OpenMP 与 Boost（`filesystem`、`program_options`、`system`、`timer`）；README 注明仅在 Ubuntu 18.04 + ROS Melodic 下实测通过，也提供 `docker/Dockerfile` 参考环境。
- **分支与数据集注意事项**：`README.md` 推荐优先切换至 `new` 分支（同步了最新版 LIO-SAM bug 修复并支持 KAIST 数据集）；测试 KITTI 时需使用包含高频 IMU 的 **KITTI raw dataset** 转换的 rosbag，而非低频 IMU 的 KITTI Odometry 数据集；若以 `IF_OFFICIAL=1` 编译官方逻辑，则应启动 `launch/run_official.launch`。

## 局限

- 本页是对 `master` 分支提交 `7b73b0de` 的静态核对（`new` 分支未在本提交快照中单独展开验证），未执行 `catkin_make` 编译或 rosbag 回放测试。
- 据 `README.md` 说明，在 KAIST `urban26` 序列上因激光雷达斜装导致有效配准点云偏少，仍会出现较大轨迹漂移且回环未能成功触发；另外用户自采 `0117-1525.bag` 数据因隐私未开源。

## 关联页面

- [robot-state-estimation-workflow](../methods/robot-state-estimation-workflow.md)
- [lidar-odometry-fusion](../methods/lidar-odometry-fusion.md)

## 参考来源

- [上游 GitHub](https://github.com/Cc19245/LVI-SAM-Easyused)
- [核对的 README](https://github.com/Cc19245/LVI-SAM-Easyused/blob/7b73b0de6d18aacbf25fd7a7a432860eebeb957e/README.md)
- [CMakeLists.txt](https://github.com/Cc19245/LVI-SAM-Easyused/blob/7b73b0de6d18aacbf25fd7a7a432860eebeb957e/CMakeLists.txt)
- [启动文件 run.launch](https://github.com/Cc19245/LVI-SAM-Easyused/blob/7b73b0de6d18aacbf25fd7a7a432860eebeb957e/launch/run.launch)
- [视觉估计节点 estimator_node.cpp](https://github.com/Cc19245/LVI-SAM-Easyused/blob/7b73b0de6d18aacbf25fd7a7a432860eebeb957e/src/visual_odometry/visual_estimator/estimator_node.cpp)
- [档案与版本信息](../../sources/repos/repo-cc19245-lvi-sam-easyused.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
