---
type: entity
project_id: cio-lio
project: https://github.com/Cionix90/cio_lio
code: https://github.com/Cionix90/cio_lio
status: complete
updated: 2026-12-09
tags: [repository, lidar, imu, odometry, ros2, point-cloud, localization]
summary: "CIO-LIO 用 IMU 去畸变和局部体素 scan-to-map 配准，在 ROS 2 中发布逐扫描位姿与协方差。"
original:
  - ../../sources/repos/cio-lio.md
sources:
  - ../../sources/repos/cio-lio.md
related:
  - ../methods/lidar-odometry-fusion.md
  - ../methods/robot-state-estimation-workflow.md
  - ../comparisons/lidar-slam-lio-vio-selection.md
  - ./fast-lio.md
---

# CIO-LIO：协方差感知激光惯性里程计 | Covariance Informed Optimization LiDAR-Inertial Odometry

## 一句话定义

CIO-LIO 用 IMU 去畸变扫描，再把扫描匹配到保存局部平面或高斯统计的体素地图，并随每帧里程计给出位姿协方差。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| LIO | LiDAR-Inertial Odometry | 激光和惯性联合估计连续运动 |
| ICP | Iterative Closest Point | 对扫描点与局部地图迭代配准 |
| RPE | Relative Pose Error | 相对运动误差，本页使用平移每米口径 |
| APE | Absolute Pose Error | 对真值轨迹的绝对误差，本页使用 SE(3) 对齐后的平移 RMSE |
| RSS | Resident Set Size | 进程当前实际占用的驻留内存 |

## 为什么重要

[激光里程计融合](../methods/lidar-odometry-fusion.md) 不只是给下游一条位姿。走廊中可能只有横向被墙面约束，而纵向很弱，逐扫描协方差能把这类方向差别传给下游估计器。与 [FAST-LIO](fast-lio.md) 的迭代卡尔曼滤波体系不同，这里以 scan-to-map ICP 为主，不能把其局部配准协方差解释为完整全局定位的保证。

## 核心原理与流程

1. 用 IMU 预积分预测扫描内运动，逐点时间参与去畸变；按距离裁剪并生成降采样关键点。
2. 在基于 Bonxai 的局部地图内，每个关键点查对应体素。平面体素贡献点到平面残差，高斯体素使用马氏距离；Geman–McClure 权重降低离群匹配影响。
3. 在接受位姿后、把本扫描加入地图前，复用最终关联估计配准的方向性不确定度，合入 IMU 去畸变噪声。若约束不足，对应方向方差升高；短窗和长窗漂移项作为额外统计，不宜直接等同逐帧 ROS 消息中的矩阵。
4. C++ 提交里程计状态并更新局部体素图；ROS 发布 `nav_msgs/Odometry`，Python 绑定可用同一核心分析录制数据。

```mermaid
flowchart LR
    S["点云与逐点时间"] --> U["基于 IMU 去畸变和采样"]
    I["IMU 测量"] --> U
    U --> P["scan-to-map ICP"]
    M["局部平面或高斯体素"] --> P
    P --> C["位姿与方向协方差"]
    I --> C
    C --> O["ROS 2 里程计"]
    P --> M
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant D as LiDAR 与 IMU ROS 话题
    participant R as ThreadedNode 缓存回调
    participant P as preprocess_loop
    participant L as odometry_loop 与 LIO 核心
    participant O as ROS 里程计发布端
    loop 每帧处理
        D->>R: PointCloud2 与 Imu
        R->>P: IMU 覆盖扫描结束后交付
        P->>P: preprocess：预积分、去畸变与关键点
        P->>L: 预处理帧进入 odometry_queue
        L->>L: align_and_update：配准和协方差
        L->>L: 提交位姿并维护地图
        L->>O: BaseNode 发布位姿与协方差
    end
```

依据 `cio_lio_ros/src/threaded_node.cpp`、`cio_lio_core/src/lio.cpp` 与 `cio_lio_ros/src/base_node.cpp`。一帧预处理依赖上一帧已提交的状态，线程并行不表示多帧位姿无序更新。

## 评测结果与选型

官方基准用 i9-14900K、32 GB、RTX 4070、Ubuntu 24.04 与 ROS 2 Jazzy，在 Odyssey / Newer College 共 14 条流实时回放，每算法、每条流各一次有效运行。下表为中位数，CSV 已重新汇总；CPU 时间统计节点进程的各线程用时总和除以包中扫描数，不等于墙钟延迟，也不包括另用的 GPU。

| 配置 | RPE 每米 | SE(3) 对齐平移 APE | CPU 时间/扫描 | 发散流数（RPE 每米大于 10%） |
|---|---:|---:|---:|---:|
| CIO-LIO | 1.92% | 1.28 m | 13.1 ms | 1/14 |
| FAST_LIO | 1.93% | 0.55 m | 30.3 ms | 0/14 |
| GLIM GPU | 1.94% | 0.86 m | 27.9 ms | 4/14 |
| GLIM CPU | 2.11% | 1.23 m | 33.5 ms | 4/14 |
| RKO-LIO | 2.68% | 2.24 m | 415 ms | 0/14 |

## 局限与风险

局部相对误差接近不代表全局绝对误差一样。CIO-LIO 在 16 线 ParkingGarage1 的单流漂移达 59.95%；完整 128 线对应流为 1.20%。RSS 中位约 384 MiB，高于 RKO-LIO 的 163 MiB，低 CPU 不等于内存最低。这是数据集回放结果，不是部署实机上的端到端跟踪时延、跨平台鲁棒性或协方差统计一致性的证明。

## 工程实践

- 移植时先核对外参方向、时间戳、IMU 噪声参数、LiDAR 量程和 QoS。默认启动阶段假设静止，移动启动会污染重力或偏置估计。
- 做版本回归可用离线 bag 运行；做在线压力测试另量队列积压、丢帧率、墙钟延迟和尾部延迟。实时回放中 best-effort IMU 可能丢包，同一包重复运行未必提供相同输入。
- 做[状态估计集成](../methods/robot-state-estimation-workflow.md)前先检查局部退化方向与下游坐标约定。发布协方差应结合实际覆盖率和误差一致性验证，不当作通用安全阈值。

## 结论

CIO-LIO 用较少 CPU 提供局部跟踪和方向性置信信息，适合资源受限平台选型时与 FAST-LIO 平行测试；取舍要同时看绝对误差、最差流和协方差表现，而不只看单个 13 ms 中位数。

## 参考来源

- [作者代码、官方文档和基准归档](../../sources/repos/cio-lio.md)

## 关联页面

- [激光里程计融合](../methods/lidar-odometry-fusion.md)
- [机器人状态估计工作流](../methods/robot-state-estimation-workflow.md)
- [LiDAR SLAM、LIO 与 VIO 选型](../comparisons/lidar-slam-lio-vio-selection.md)
- [FAST-LIO](fast-lio.md)

## 推荐继续阅读

- [官方基准协议与结果](https://github.com/Cionix90/cio_lio/blob/096b23239273122b9f2d73c26e38d586392f95d6/docs/pages/benchmark.md)
