---
type: entity
status: complete
project_id: repo-hkust-aerial-robotics-gvins
updated: '2026-12-10'
tags:
- repo
- github
summary: HKUST-Aerial-Robotics/GVINS 的独立仓库级详情；基于 VINS-Mono 框架紧耦合融合原始 GNSS 伪距/多普勒观测量、视觉特征与 IMU 的全局一致 6-DoF 状态估计系统。
code: https://github.com/HKUST-Aerial-Robotics/GVINS
repository_owner: HKUST-Aerial-Robotics
original:
- ../../sources/repos/repo-hkust-aerial-robotics-gvins.md
sources:
- ../../sources/repos/repo-hkust-aerial-robotics-gvins.md
related:
- ../methods/robot-state-estimation-workflow.md
- ../methods/lidar-odometry-fusion.md
---

# GVINS 仓库详情 | HKUST-Aerial-Robotics/GVINS

## 一句话定义

`HKUST-Aerial-Robotics/GVINS` 是香港科技大学空中机器人实验室开源的紧耦合 GNSS-视觉-惯性状态估计系统，在 VINS-Mono 滑动窗口非线性优化框架中引入原始 GNSS 伪距与多普勒测量，实现局部平滑且全局无漂移的 6-DoF 定位。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| GNSS | Global Navigation Satellite System | 全球导航卫星系统，支持 GPS、GLONASS、Galileo 与 BeiDou 多星座原始观测 |
| VIO | Visual-Inertial Odometry | 视觉惯性里程计，构成系统局部高精度连续估计主干 |
| ECEF | Earth-Centered, Earth-Fixed | 地心地固坐标系，GVINS 在该全球坐标系及局部 ENU 对齐下求解位姿 |
| ENU | East-North-Up | 东北天局部导航坐标系，系统通过 `yaw_enu_local` 与 `R_ecef_enu` 实现在线对齐 |

## 为什么重要

松耦合 GPS+VIO 在卫星信号遮挡（高楼峡谷、树冠、室内外穿行）时常出现定位跳变或无法利用少数可见星信息。GVINS 直接把单星原始伪距、多普勒频移、电离层及接收机钟差/钟漂因子（`gnss_psr_dopp_factor`、`gnss_dt_ddt_factor` 等）写入与视觉重投影和 IMU 预积分同一个 Ceres 因子图中，即使在仅剩少量卫星或 GNSS 暂时拒止后重连，也能保持局部平滑并在全局恢复无漂移位姿。

## 核心机制与资料入口

系统由三个 ROS 1（`catkin`）功能包组成，并依赖外部消息/工具包 `gnss_comm`：

1. **相机标定模块（`camera_model` / `gvins_camera_model`）**：集成 `camodocal` 相机模型（Pinhole、Equidistant、CataCamera、Scaramuzza 等）与内参标定入口。
2. **视觉前端模块（`feature_tracker` / `gvins_feature_tracker`）**：`feature_tracker_node.cpp` 订阅相机图像，按设定频率提取与光流跟踪特征点并发布 `/gvins_feature_tracker/feature`（`sensor_msgs::PointCloud`）与 `/gvins_feature_tracker/restart`。
3. **紧耦合状态估计后端（`estimator` / `gvins`）**：`estimator_node.cpp` 订阅 IMU、前端特征、GNSS 原始观测/星历/电离层参数及硬件时间脉冲触发话题（或固定时间偏置），在独立 `process()` 线程内通过 `getMeasurements()` 对齐三源数据，再依次调用 `Estimator::processIMU()`、`Estimator::processGNSS()` 与 `Estimator::processImage()` 执行 GNSS-VI 联合初始化（`GNSSVIAlign`）及滑动窗口非线性优化，并发布里程计与关键帧点云。

### 项目流程

```mermaid
flowchart LR
    Cam["相机图像"] -->|"gvins_feature_tracker"| Feat["/gvins_feature_tracker/feature"]
    IMU["IMU 原始测量"] -->|"pre_integrations + predict()"| Est["gvins estimator_node (process 线程)"]
    Feat --> Est
    GNSS["GNSS 原始观测/星历 (gnss_comm)"] -->|"时间同步 (PPS / time_diff)"| Est
    Est -->|"Ceres 滑窗联合优化 (ECEF + ENU)"| Out["全局一致 6-DoF 位姿与点云话题"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant Launch as "roslaunch (visensor_f9p.launch)"
    participant FT as "gvins_feature_tracker (feature_tracker_node.cpp)"
    participant Node as "gvins (estimator_node.cpp)"
    participant Est as "Estimator (estimator.cpp)"

    Launch->>FT: 启动特征跟踪节点并加载 config_path
    Launch->>Node: 启动估计器节点并开启 process() 线程
    FT->>Node: 发布特征点云 /gvins_feature_tracker/feature
    Node->>Node: imu_callback() 缓存 IMU 并触发高频前向 predict()
    Node->>Node: gnss_meas_callback() 与时间同步回调更新 time_diff_gnss_local
    loop 后台线程 process()
        Node->>Node: getMeasurements() 从缓冲队列对齐 IMU, Feature, GNSS
        Node->>Est: processIMU(dt, acc, gyr) 累加预积分
        Node->>Est: processGNSS(gnss_msg) 写入卫星伪距/多普勒观测
        Node->>Est: processImage(image, header) 执行初始化与 Ceres 滑窗优化
        Node->>Node: pubOdometry() / pubTF() 并调用 update() 刷新前向状态
    end
```

*图依据：`estimator/launch/visensor_f9p.launch`、`feature_tracker/src/feature_tracker_node.cpp`、`estimator/src/estimator_node.cpp` 与 `estimator/src/estimator.cpp`。*

## 工程实践

- **时间同步关键约束**：`estimator_node.cpp` 中通过 `MAX_GNSS_CAMERA_DELAY`（0.05 s）对齐 GNSS 与图像时间戳；支持在线硬件脉冲对齐（`GNSS_LOCAL_ONLINE_SYNC` 配合 `LocalSensorExternalTrigger` 与 `gnss_tp_info`）或离线指定固定偏置 `GNSS_LOCAL_TIME_DIFF`，部署实机前须先核对接收机（如 u-blox F9P）与 VI 传感器的硬同步链路。
- **环境依赖与 Docker**：原生依赖 ROS Kinetic、Eigen 3.3.3、Ceres 1.12.0 与 `HKUST-Aerial-Robotics/gnss_comm`；仓库提供 `docker/Dockerfile` 与 `docker/run.sh <LAUNCH_FILE>` 以隔离老旧依赖版本。
- **许可字段提醒**：根目录 `LICENCE` 与 `estimator/package.xml` 明确为 GPLv3，但 `camera_model/package.xml` 与 `feature_tracker/package.xml` 的 `<license>` 标签仍为 `TODO`。

## 局限

- 本页基于固定提交 `d2cf40b49c6e` 的源码与配置文件静态核对，未在本环境编译 `catkin` 工作空间、构建 Docker 镜像或下载 `GVINS-Dataset` 运行验证。
- 代码面向 ROS 1（`roscpp`）编写，迁移至 ROS 2 环境需重构节点通信、`gnss_comm` 消息定义及外部触发同步接口。

## 关联页面

- [robot-state-estimation-workflow](../methods/robot-state-estimation-workflow.md)
- [lidar-odometry-fusion](../methods/lidar-odometry-fusion.md)

## 参考来源

- [上游 GitHub](https://github.com/HKUST-Aerial-Robotics/GVINS)
- [核对的 README](https://github.com/HKUST-Aerial-Robotics/GVINS/blob/d2cf40b49c6eb0e6ad3caa4f613713983be3fd74/README.md)
- [visensor_f9p.launch](https://github.com/HKUST-Aerial-Robotics/GVINS/blob/d2cf40b49c6eb0e6ad3caa4f613713983be3fd74/estimator/launch/visensor_f9p.launch)
- [estimator_node.cpp](https://github.com/HKUST-Aerial-Robotics/GVINS/blob/d2cf40b49c6eb0e6ad3caa4f613713983be3fd74/estimator/src/estimator_node.cpp)
- [feature_tracker_node.cpp](https://github.com/HKUST-Aerial-Robotics/GVINS/blob/d2cf40b49c6eb0e6ad3caa4f613713983be3fd74/feature_tracker/src/feature_tracker_node.cpp)
- [档案与版本信息](../../sources/repos/repo-hkust-aerial-robotics-gvins.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
