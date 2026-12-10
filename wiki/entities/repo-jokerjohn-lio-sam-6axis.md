---
type: entity
status: complete
project_id: repo-jokerjohn-lio-sam-6axis
updated: '2026-12-10'
tags:
- repo
- github
summary: JokerJohn/LIO_SAM_6AXIS 的仓库级技术档案；适配 6 轴 IMU 与低成本 GNSS（内置 GeographicLib ENU 转换）的 LIO-SAM 激光惯性 SLAM 开源分支。
code: https://github.com/JokerJohn/LIO_SAM_6AXIS
repository_owner: JokerJohn
original:
- ../../sources/repos/repo-jokerjohn-lio-sam-6axis.md
sources:
- ../../sources/repos/repo-jokerjohn-lio-sam-6axis.md
related:
- ../methods/robot-state-estimation-workflow.md
- ../methods/lidar-odometry-fusion.md
---

# LIO_SAM_6AXIS 仓库详情 | JokerJohn/LIO_SAM_6AXIS

## 一句话定义

`JokerJohn/LIO_SAM_6AXIS` 是对经典激光惯性紧耦合 SLAM 框架 LIO-SAM 的工程改进版本，专门适配无磁力计姿态输出的 6 轴 IMU 及原始 GNSS（`NavSatFix`）接入，并内置 GPS 约束可视化与多传感器数据集配置。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| LIO | LiDAR-Inertial Odometry | 激光惯性里程计，融合三维激光雷达点云与高频 IMU 预积分估计载体位姿 |
| IMU | Inertial Measurement Unit | 惯性测量单元，本分支重点支持不直接输出 9 轴绝对姿态的 6 轴 IMU |
| GNSS | Global Navigation Satellite System | 全球导航卫星系统，通过 `simpleGpsOdom.cpp` 将经纬高转换为局部 ENU 里程计 |
| ENU | East-North-Up | 东北天局部笛卡尔坐标系，作为因子图引入绝对 GPS 位置约束的参考系 |

## 为什么重要

原版 LIO-SAM 要求 9 轴 IMU 提供绝对航向/横滚俯仰角初值，且接入 GPS 需额外配置 `robot_localization` 进行 UTM 转换与融合，在搭载低成本 6 轴 IMU（常见于工业套件或手持平台）或室外复杂 GNSS 环境下调参门槛较高。`LIO_SAM_6AXIS` 直接内置 `GeographicLib` 实现了从 `sensor_msgs/NavSatFix` 到局部 ENU `/gps_odom` 的单节点转换，降低了 FusionPortable、Hilti、Ouster-128 与 VLP-16 等多平台测试成本。

## 核心机制与资料入口

根据 `LIO-SAM-6AXIS/CMakeLists.txt`、`module_loam.launch`、`fp_outdoors.launch` 与 `simpleGpsOdom.cpp`，系统由以下 ROS 节点协同完成状态估计与建图：
1. **点云去畸变与特征提取**：`lio_sam_6axis_imageProjection`（`src/imageProjection.cpp`）利用 IMU 积分运动对单帧激光点云去畸变并投影至距离图像，输出自定义消息 `cloud_info.msg`；`lio_sam_6axis_featureExtraction`（`src/featureExtraction.cpp`）据此提取角点与平面特征。
2. **IMU 预积分与前端里程计**：`lio_sam_6axis_imuPreintegration`（`src/imuPreintegration.cpp`）基于 GTSAM 实现高频 IMU 因子图预积分与零偏估计，并与激光里程计位姿紧密耦合。
3. **后端因子图与 GPS 约束**：`lio_sam_6axis_gpsOdometry`（`src/simpleGpsOdom.cpp`）订阅 `gpsTopic`（`sensor_msgs/NavSatFix`），以首帧有效定位初始化 `GeographicLib::LocalCartesian` 原点并将后续 LLA 转换为 `/gps_odom` 与 `/gps_path`；`lio_sam_6axis_mapOptmization`（另含 `mapOptmizationGps.cpp`）融合激光匹配、回环检测与 GPS 约束构建全局一致性点云地图，并提供 `/lio_sam_6axis/save_map`（`save_map.srv`）服务导出地图。配套子包 `rviz_satellite` 可在 RViz 中叠加卫星瓦片地图辅助室外定位校验。

### 项目流程

```mermaid
flowchart LR
    LiDAR["LiDAR 原始点云"] --> Proj["imageProjection 点云去畸变"]
    IMU["6 轴 IMU 数据"] --> Proj
    IMU --> Preint["imuPreintegration (GTSAM 预积分)"]
    Proj --> Feat["featureExtraction 特征提取"]
    GNSS["GNSS NavSatFix"] --> GPS["simpleGpsOdom (GeographicLib LLA→ENU)"]
    Feat --> MapOpt["mapOptmization 后端因子图与回环"]
    Preint --> MapOpt
    GPS -->|/gps_odom| MapOpt
    MapOpt --> SaveMap["服务 save_map 导出点云地图"]
    MapOpt --> RViz["RViz + rviz_satellite 可视化"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant Launch as "ROS Launch (fp_outdoors.launch / module_loam.launch)"
    participant GPS as "GPS 节点 (lio_sam_6axis_gpsOdometry)"
    participant Proj as "点云投影 (lio_sam_6axis_imageProjection)"
    participant Feat as "特征提取 (lio_sam_6axis_featureExtraction)"
    participant Preint as "IMU 预积分 (lio_sam_6axis_imuPreintegration)"
    participant Map as "后端建图 (lio_sam_6axis_mapOptmization)"

    Launch->>GPS: "加载 YAML 参数并启动 NavSatFix→ENU 转换"
    Launch->>Proj: "启动点云去畸变节点"
    Launch->>Preint: "启动 GTSAM IMU 预积分节点"
    Launch->>Map: "启动全局优化与 /lio_sam_6axis/save_map 服务"
    loop "每个激光扫描帧与 IMU/GNSS 周期"
        Proj->>Feat: "结合 IMU 运动发布去畸变 cloud_info 消息"
        Feat->>Map: "发布边缘/平面特征点云"
        GPS-->>Map: "发布局部 ENU /gps_odom 约束"
        Map-->>Preint: "反馈优化后的关键帧位姿以重置预积分偏差"
    end
```

图依据：基于提交 `d4318f7` 下的 `LIO-SAM-6AXIS/CMakeLists.txt`、`LIO-SAM-6AXIS/launch/include/module_loam.launch`、`LIO-SAM-6AXIS/launch/fp_outdoors.launch` 与 `LIO-SAM-6AXIS/src/simpleGpsOdom.cpp` 整理。

## 工程实践

- **Docker 与依赖版本**：仓内 `Dockerfile` 基于 `nvidia/cuda:10.2-devel-ubuntu18.04` 安装 `ros-melodic-desktop-full`、PCL、OpenCV 与特定提交的 GTSAM 4.0.2（并按 `lidar_align` 冲突说明备份 `/usr/include/flann/ext/lz4*.h`），使用 `catkin build` 编译工作空间。
- **典型运行与地图保存**：以 VLP-16 或 FusionPortable 数据集为例，修改 launch 文件中的 `bag_path` 后运行 `roslaunch lio_sam_6axis test_vlp16.launch`（或 `fp_indoors.launch` / `fp_outdoors.launch`），建图结束后执行 `rosservice call /lio_sam_6axis/save_map` 将结果写入 `LIO-SAM-6AXIS/data/`。
- **演进提示**：README 中「Latest News (2025-05-23)」明确标注作者认为在该框架上继续做大幅增强较困难，推荐新项目优先考虑其多会话建图后继方案 `JokerJohn/MS-Mapping`。

## 局限

- 本页是对固定提交 `d4318f70ef2e04dbe6e4b9d42a805140d41f09f7` 的静态源码与配置文件核对，未构建 Docker 镜像或回放 rosbag 数据集。
- `LIO-SAM-6AXIS/package.xml` 中 `<license>` 仍标注为 `TODO`，仓库根目录未附带统一 `LICENSE` 文件（仅 `ThirdParty/GeographicLib` 与 `rviz_satellite` 各自声明协议），商用或二次分发前须向原著与上游 LIO-SAM 确认授权。
- 面向 ROS1 Melodic 与 GTSAM 4.0.2 编写，在较新 Ubuntu/ROS 2 系统上编译需自行处理 GTSAM 与 PCL/Eigen 接口兼容性；室外长距离高程漂移受 GNSS 质量与 `GeographicLib` 局部原点选址影响。

## 关联页面

- [robot-state-estimation-workflow](../methods/robot-state-estimation-workflow.md)
- [lidar-odometry-fusion](../methods/lidar-odometry-fusion.md)

## 参考来源

- [上游 GitHub](https://github.com/JokerJohn/LIO_SAM_6AXIS)
- [核对的 README](https://github.com/JokerJohn/LIO_SAM_6AXIS/blob/d4318f70ef2e04dbe6e4b9d42a805140d41f09f7/README.md)
- [构建清单 CMakeLists.txt](https://github.com/JokerJohn/LIO_SAM_6AXIS/blob/d4318f70ef2e04dbe6e4b9d42a805140d41f09f7/LIO-SAM-6AXIS/CMakeLists.txt)
- [GPS 里程计源码 simpleGpsOdom.cpp](https://github.com/JokerJohn/LIO_SAM_6AXIS/blob/d4318f70ef2e04dbe6e4b9d42a805140d41f09f7/LIO-SAM-6AXIS/src/simpleGpsOdom.cpp)
- [档案与版本信息](../../sources/repos/repo-jokerjohn-lio-sam-6axis.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
