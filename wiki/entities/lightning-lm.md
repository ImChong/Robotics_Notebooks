---
type: entity
project_id: lightning-lm
status: complete
updated: 2026-12-18
code: https://github.com/gaoxiang12/lightning-lm
repository_owner: gaoxiang12
tags: [repo, lidar, slam, localization, ros2, gaussian-splatting]
original:
  - ../../sources/repos/lightning-lm.md
sources:
  - ../../sources/repos/lightning-lm.md
related:
  - ../methods/lidar-odometry-fusion.md
  - ../methods/robot-state-estimation-workflow.md
  - ./fast-lio.md
  - ./lidar-localization-ros2.md
  - ../comparisons/lidar-slam-lio-vio-selection.md
  - ../../roadmap/depth-navigation.md
summary: "ROS 2 激光惯性建图与预建地图定位系统，支持分块点云、可选回环和二维栅格，可选 GPU 离线重建 3DGS。"
---

# Lightning-LM：激光惯性建图与分块地图定位 | LiDAR-Inertial Mapping and Tiled-Map Localization

## 一句话定义

Lightning-LM 把**从零建图**和**沿预建地图定位**拆成两个入口：建图用 LiDAR 与 IMU 生成分块点云，定位把新扫描配准到附近地图块。新版还能接相机做离线 3D Gaussian Splatting（3DGS），但视觉重建不是定位的必经步骤。

## 英文缩写速查

| 缩写 | 英文全称 | 在本项目中 |
| --- | --- | --- |
| LIO | LiDAR-Inertial Odometry | 激光与惯性融合里程计 |
| NDT | Normal Distributions Transform | 把激光扫描配准到点云地图 |
| TF | Transform | ROS 2 坐标变换 |
| 3DGS | 3D Gaussian Splatting | 用高斯基元渲染场景 |

## 为什么重要

同一份录包可先做地图，再单独测试定位。这样能把建图漂移、地图接缝附近的配准问题和下游导航错误分开排查，不必先搭好整套导航系统。

## 核心机制

| 路径 | 输入与输出 | 关键机制 |
| --- | --- | --- |
| 建图 | ROS 2 话题或 bag → 分块点云与全局点云 | AA-FasterLIO 产生关键帧；回环可选，开启后保存采用优化位姿；g2p5 可另存 ROS 兼容的二维栅格 |
| 定位 | 预建地图 + LiDAR/IMU → 平滑位姿，可选 TF | LIO 预测辅助 scan-to-map NDT；按需加载附近地图块；动态层可设保留策略 |
| 离线重建 | 同步 RGB + 轨迹 + 全局点云 → 可渲染高斯场景及可选平面纹理 | 可用本项目的 LIO/回环结果，也可导入外部 TUM 轨迹及 PCD 跳过 LIO |

```mermaid
flowchart LR
    S["LiDAR 与 IMU"] --> L["AA-FasterLIO 与关键帧"]
    L --> C["可选回环优化"]
    C --> M["分块点云地图"]
    L -->|"未开启回环"| M
    L --> G["可选二维栅格"]
    M --> N["分块加载与 NDT 定位"]
    S --> N
    N --> T["平滑位姿 / 可选 TF"]
    M --> R["可选离线 3DGS"]
    I["RGB 与同步位姿"] --> R
```

## 源码运行时序

核对 [离线建图入口](https://github.com/gaoxiang12/lightning-lm/blob/e692c4c0d418831dffa61ec56c74965d87b84459/src/app/run_slam_offline.cc)、[建图系统](https://github.com/gaoxiang12/lightning-lm/blob/e692c4c0d418831dffa61ec56c74965d87b84459/src/core/system/slam.cc)、[在线定位入口](https://github.com/gaoxiang12/lightning-lm/blob/e692c4c0d418831dffa61ec56c74965d87b84459/src/app/run_loc_online.cc)与[定位系统](https://github.com/gaoxiang12/lightning-lm/blob/e692c4c0d418831dffa61ec56c74965d87b84459/src/core/system/loc_system.cc)。

```mermaid
sequenceDiagram
    participant B as ROS 2 bag
    participant S as SlamSystem
    participant M as 地图目录
    participant O as LocSystem
    participant N as Localization / NDT
    B->>S: 分发 IMU 和 LiDAR 消息
    S->>S: 更新关键帧，按配置回环
    S->>M: SaveMap 输出分块点云
    opt 启用离线 NDT-Anchored 3DGS
        S->>S: 构建高斯及可选平面纹理
    end
    O->>N: 用 system.map_path 初始化
    M-->>N: 提供局部地图块
    O->>N: 转发在线点云与 IMU
    N-->>O: 配准与平滑结果，按 pub_tf 广播
```

## 工程实践

- **先跑 CPU 建图，再验证定位。** Ubuntu 22.04 / ROS 2 Humble 可从 NCLT bag 起步。当前 CMake 默认启用 3DGS；只跑激光链路用 [构建脚本](https://github.com/gaoxiang12/lightning-lm/blob/e692c4c0d418831dffa61ec56c74965d87b84459/scripts/build_ros2_gs3d.sh)的 `--cpu`。用 `run_slam_offline` 生成地图，再用 `run_loc_offline` 核对定位；在线入口以单位变换设初始位姿，不代表支持任意地点无先验启动。**保存时用新目录：**固定版本的 `SaveMap` 会清空已存在的输出目录。
## 局限与实验口径

- **位姿频率不是误差或端到端时延。** README 给出随 IMU 的 50–100 Hz TF 输出；32 线雷达、无 UI 时报告定位约 0.8 个 CPU 核、建图约 1.2 个核。没有据此推断硬件无关的性能。多层数据能建图也不等于能闭环；高度约束不能直接套到多层场景。
- **重建指标不是定位精度。** [Oxford Spires 四序列报告](https://github.com/gaoxiang12/lightning-lm/blob/e692c4c0d418831dffa61ec56c74965d87b84459/results/oxford_spires_4seq_benchmark_20261210.md)的新视角前景均值为 28.03 dB PSNR、0.785 SSIM、0.1489 LPIPS。Retail_Street 的 0.139 m 是 8 帧渲染深度相对 LiDAR 的 MAE；离线重建与在线基线的对比不是同预算吞吐评测。
- **公开源码不等于已授权再分发。** 此版本仓库根目录未见许可证文件，`package.xml` 仍是许可证占位。作者另链接 [云深处适配仓](https://github.com/DeepRoboticsLab/lightning-lm-deep-robotics)，不把其硬件演示归为本次复现。本次只做静态核对，未运行 ROS 2、GPU 重建或真机。

## 关联

- [LiDAR 里程计与融合](../methods/lidar-odometry-fusion.md)：对照前端如何利用点云与 IMU。
- [机器人状态估计与定位](../methods/robot-state-estimation-workflow.md)：接入导航时区分短时连续的里程计与可能因地图配准发生跳变的全局位姿。
- [lidar_localization_ros2](./lidar-localization-ros2.md)：对照仅消费已有地图的工程，以及其单独的 BBS 全局初始化。

## 参考来源

- [官方资料归档与版本](../../sources/repos/lightning-lm.md)

## 继续阅读

从[导航纵深 Stage 1](../../roadmap/depth-navigation.md)回到定位与建图选型，再看 [LiDAR / LIO / VIO 的部署取舍](../comparisons/lidar-slam-lio-vio-selection.md)。
