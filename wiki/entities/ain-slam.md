---
type: entity
project_id: ain-slam
repository_owner: RyuYamamoto
tags: [repo, slam, lidar, odometry, sensor-fusion, ros2, navigation]
status: complete
updated: 2026-12-31
code: https://github.com/RyuYamamoto/ain_slam
summary: "ain_slam 是 ROS 2 Jazzy 的 C++20 激光惯性固定滞后优化里程计和独立全局回环建图系统。"
original:
  - ../../sources/repos/ain-slam.md
sources:
  - ../../sources/repos/ain-slam.md
related:
  - ../methods/lidar-odometry-fusion.md
  - ../methods/robot-state-estimation-workflow.md
  - ./fast-lio.md
  - ./cio-lio.md
---

# ain_slam：ROS 2 激光惯性里程计与三维 SLAM

## 一句话定义

使用点到平面 LiDAR 残差与预积分 IMU，在固定滞后窗联合优化局部位姿，并由可选全局位姿图回环矫正地图。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| LIO | LiDAR-Inertial Odometry | 激光惯性里程计 |
| SLAM | Simultaneous Localization and Mapping | 定位与建图 |
| ATE | Absolute Trajectory Error | 绝对轨迹误差 |
| RPE | Relative Pose Error | 相对位姿误差 |
| TF | Transform | ROS 坐标变换 |

## 为什么重要

局部里程计和全局地图各承担不同的导航接口，输入完整性与退化几何决定实际可用性。

## 核心机制

- ain_core：点到平面因子和 fixed-lag 求解器；ain_lio：时间戳检查、传感器到 base 的 TF 外参、IMU 预积分、局部匹配与状态发布；ain_slam_3d：关键帧、地点识别与回环、全局图及校正地图。
- 默认里程计由传感输入驱动，不是固定 publish_frequency。并行墙面可靠时可用于走廊航向约束，走廊轴向仍可能退化；历史体素容量与当前关键帧数量独立。
- SLAM 可选回环；里程计发布 odom→base_link，全局层发布 map→odom。README 同步相机画面只用于可视对照，未作为 LIO 输入。

```mermaid
flowchart LR
  A["LiDAR 扫描与时间戳"] --> C["外参与输入校验"]
  B["IMU 测量"] --> C
  C --> D["固定滞后联合优化"]
  D --> E["本地位姿与局部地图"]
  E --> F["关键帧与回环检测"]
  F --> G["全局位姿图"]
  G --> H["校正地图与 map 到 odom"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  participant R as ROS 2 传感话题
  participant N as AinLioNode
  participant L as AinLio process
  participant S as SLAM process_scans
  participant C as process_loops
  R->>N: PointCloud2 与 Imu
  N->>L: insert_points 与 insert_imu
  N->>L: process
  L-->>N: 有效位姿和扫描
  N->>S: 可选 lio_scan
  S->>C: submit_loop
  C-->>S: 匹配与候选约束
  S->>S: 接受约束并更新快照
```

固定提交 [7d9dda9](https://github.com/RyuYamamoto/ain_slam/tree/7d9dda993e3884adb685cc29552914e2e7098149)，核对 ain_lio/src/ain_lio_node.cpp、ain_slam_3d/src/ain_slam_3d_node.cpp；回环 worker 结果与正常扫描由处理线程依序应用。

## 评测与工程实践

官方 README 未给定量表，但同版本 docs/lio-accuracy/experiments.md 提供历史体素开关配对结果（SLAM关闭，0.25m voxel、4线程、历史可选4,194,304样本）。

| 01 序列 | 不保留历史 | 保留历史 |
| --- | ---: | ---: |
| 全程 ATE | 587.953 mm | 366.359 mm |
| 回访位置 RMSE | 859.014 mm | 204.935 mm |
| 1s平移 RPE | 65.31689 mm | 65.26168 mm |

01按 15,262共同时间戳对照，ATE分别为366.359（ain_lio）、362.163（FAST-LIO）、362.060mm（DLIO）。简短片段配对优化后处理到发布 p95 中位35.343→33.038ms；全序列单次回放处理到发布36.51ms，回调到发布141.06ms；不可直接宣称30ms预算满足。另有回环开关 benchmark，但未见其全局定量报告。不同负载和传输输入完整性会影响结果。

## 结论

- 先以相同外参与时间戳复放 Newer College，校验输入计数、输出完整和队列是否排空。
- 局部定位与全局回环分别验收，不能相互代替。
- 历史默认关闭；开启后同时比较重新访问误差、内存及尾延迟。
- 用长廊场景分别统计沿轴与横向误差，而不仅看总 ATE。

## 工程实践

先用仿真或录制观测验证抢占/恢复接口、统计误停与漏检，不直接用模型回包替代硬件急停。

## 局限与风险

个人项目，未独立重新构建 ROS 2 或运行 rosbag/Tsukuba 真机；文档数据为作者历史配对实验，不是当前默认全局 SLAM 结果。需 ROS 2 Jazzy、fast_gicp underlay、标定 TF 和真实数据；官方仓库 Apache-2.0，演示数据单独许可。

## 参考来源

- [源码与作者实验文档](../../sources/repos/ain-slam.md)

## 关联页面

- [激光里程计融合](../methods/lidar-odometry-fusion.md)
- [机器人状态估计工作流](../methods/robot-state-estimation-workflow.md)
- [FAST-LIO](fast-lio.md)
- [CIO-LIO](cio-lio.md)
- [导航纵深](../../roadmap/depth-navigation.md)

## 推荐继续阅读

- [官方代码与文档](https://github.com/RyuYamamoto/ain_slam)
