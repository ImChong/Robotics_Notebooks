---
type: entity
tags: [repo, lidar, loam, ground-vehicle, slam, hku]
status: complete
updated: 2026-11-18
related:
  - ../entities/fast-lio.md
  - ../comparisons/lidar-slam-lio-vio-selection.md
sources:
  - ../../sources/repos/lego_loam.md
summary: "LeGO-LOAM 是轻量地面优化激光 SLAM：点云分割与地面约束，适合起伏地形上的地面车辆。"
original: ../../sources/repos/lego_loam.md
---

# LeGO-LOAM

**LeGO-LOAM** 在 LOAM 基础上增加 **地面分割与地面优化**，降低起伏地形的漂移。

## 一句话定义

**LeGO-LOAM**：LeGO-LOAM 是轻量地面优化激光 SLAM：点云分割与地面约束，适合起伏地形上的地面车辆。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SLAM | Simultaneous Localization and Mapping | 同步定位与建图 |
| ROS 2 | Robot Operating System 2 | 机器人系统集成与通信的常用中间件 |
| LIO | LiDAR-Inertial Odometry | 激光-惯性里程计 |
| LiDAR | Light Detection and Ranging | 激光雷达，地形感知与建图主传感器 |
| VIO | Visual-Inertial Odometry | 视觉-惯性里程计，融合相机与 IMU 估计位姿 |

## 为什么重要

- **地面机器人友好**：分割地面点、利用几何约束。
- **轻量**：相对完整 3D 图优化 SLAM 更易部署。

## 核心结构/机制

| 阶段 | 说明 |
|------|------|
| **Projection** | 深度图投影 |
| **Segmentation** | 地面/非地面 |
| **Optimization** | scan-to-scan + mapping |

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

## 常见误区或局限

- **地面假设**：空中或楼梯密集场景假设失效。
- **ROS2**：社区以 ROS1 为主，迁移需评估。

## 核心机制

LeGO-LOAM 是轻量地面优化激光 SLAM：点云分割与地面约束，适合起伏地形上的地面车辆。

## 源码运行时序图

入口：`roslaunch lego_loam run.launch`（启动 `imageProjection`、`featureAssociation`、`mapOptmization`、`transformFusion` 四个节点，另起 rviz 与两个静态 TF；数据来自 `rosbag play *.bag --clock` 或真实 `/velodyne_points`、`/imu/data`）。

```mermaid
sequenceDiagram
    participant Src as 传感器/rosbag<br/>/velodyne_points, /imu/data
    participant IP as imageProjection.cpp<br/>ImageProjection::cloudHandler
    participant FA as featureAssociation.cpp<br/>FeatureAssociation
    participant MO as mapOptmization.cpp<br/>mapOptimization
    participant LC as loopClosureThread<br/>(std::thread, 1 Hz)
    participant TF as transformFusion.cpp<br/>TransformFusion
    Src->>IP: PointCloud2 (pointCloudTopic)
    Note over IP: projectPointCloud → groundRemoval → cloudSegmentation
    IP->>FA: /segmented_cloud, /segmented_cloud_info, /outlier_cloud
    Src->>FA: Imu (imuHandler)
    loop main 200 Hz: spinOnce + runFeatureAssociation
        Note over FA: 三路时间戳差 < 0.05 s 才处理<br/>adjustDistortion → calculateSmoothness → markOccludedPoints → extractFeatures
        FA->>FA: updateInitialGuess → updateTransformation → integrateTransformation
        FA->>MO: /laser_cloud_corner_last, /laser_cloud_surf_last, /outlier_cloud_last
        FA->>MO: /laser_odom_to_init
        FA->>TF: /laser_odom_to_init
    end
    Src->>MO: Imu (imuHandler)
    loop main 200 Hz: spinOnce + MO.run()
        Note over MO: 时间戳对齐后，按 mappingProcessInterval 节流<br/>transformAssociateToMap → extractSurroundingKeyFrames → downsampleCurrentScan
        MO->>MO: scan2MapOptimization → saveKeyFramesAndFactor (gtsam iSAM2 update) → correctPoses
        MO->>TF: /aft_mapped_to_init
        MO-->>Src: publishTF (tfBroadcaster.sendTransform)
    end
    loop 1 Hz (loopClosureEnableFlag 开启时)
        LC->>MO: performLoopClosure → detectLoopClosure → isam->update
    end
    TF-->>Src: /integrated_to_init + tf 广播
```

图依据：RobustFieldAutonomyLab/LeGO-LOAM@896a7a9，读过 README.md、LeGO-LOAM/launch/run.launch、include/utility.h、src/imageProjection.cpp、featureAssociation.cpp、mapOptmization.cpp、transformFusion.cpp。

## 参考来源

- [sources/repos/lego_loam.md](../../sources/repos/lego_loam.md)
- [RobustFieldAutonomyLab/LeGO-LOAM](https://github.com/RobustFieldAutonomyLab/LeGO-LOAM)
- 源码核对（2026-11-02）：RobustFieldAutonomyLab/LeGO-LOAM@896a7a9，读过 README.md、LeGO-LOAM/launch/run.launch、include/utility.h、src/imageProjection.cpp、src/featureAssociation.cpp、src/mapOptmization.cpp、src/transformFusion.cpp；时序图依据以上文件，未运行代码。

## 关联页面

- [里程计与激光雷达融合定位](../methods/lidar-odometry-fusion.md) — 地面约束、点云分割与扫描匹配共同影响地面平台的位姿估计。
- [Gauss-Newton（高斯-牛顿法）](../methods/gauss-newton.md) — 可沿残差最小二乘分析地面/特征约束的可观性，不把优化收敛等同地图无漂移。

- [FAST-LIO](../entities/fast-lio.md)
- [LiDAR / LIO / VIO 选型](../comparisons/lidar-slam-lio-vio-selection.md)

## 推荐继续阅读

- https://arxiv.org/abs/1802.06611
