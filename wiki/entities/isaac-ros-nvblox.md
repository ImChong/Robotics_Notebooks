---
type: entity
tags: [repo, nvidia, ros2, tsdf, esdf, mapping, nav2]
status: complete
updated: 2026-12-10
original:
  - ../../sources/repos/isaac_ros_nvblox.md
related:
  - ./robotis-ai-worker-isaac-cumotion.md
  - ../entities/isaac-ros-visual-slam.md
  - ../entities/navigation2.md
  - ../overview/navigation-slam-autonomy-stack.md
  - ./paper-occanyscene.md
sources:
  - ../../sources/repos/isaac_ros_nvblox.md
summary: "Isaac ROS Nvblox 用 GPU 维护 TSDF/ESDF 体素地图，为 Nav2 提供 3D 障碍与局部代价，支持动态场景重建。"
---

# Isaac ROS Nvblox

## 一句话定义

**isaac_ros_nvblox**（[NVIDIA-ISAAC-ROS/isaac_ros_nvblox](https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_nvblox)）在 GPU 上维护 **TSDF/ESDF 3D 体素地图**，将深度/RGB-D/激光深度投影融合为距离场并发布给 Nav2 或运动规划器避障。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| GPU | Graphics Processing Unit | 图形处理器，大规模并行仿真训练的算力基础 |
| RGB | Red-Green-Blue | 彩色图像通道，常与深度 (RGB-D) 配合 |
| SLAM | Simultaneous Localization and Mapping | 同步定位与建图 |
| LIO | LiDAR-Inertial Odometry | 激光-惯性里程计 |

## 为什么重要

- **3D 避障**：弥补纯 2D 激光对悬空/桌面障碍的盲区。
- **与 cuVSLAM 协同**：感知—建图—规划链在 Isaac ROS 内闭环。
- **操作 ESDF**：cuMotion 可消费 Nvblox **ESDF** 做动态避障（例：[AI Worker × cuMotion](./robotis-ai-worker-isaac-cumotion.md)）。
- 适合 **Jetson AMR**、仓储机器人等需要 **动态障碍** 更新的场景。

## 核心机制

NvbloxNode 在 ROS 2 回调组中将深度/彩色图像入队，并在固定 tick 定时器中按 TF 查表对齐全局位姿，随后调用底层 `MultiMapper` 执行 TSDF 积分、体素衰减与 ESDF 更新，并周期切片输出 `DistanceMapSlice` 与占据栅格。

```mermaid
flowchart LR
  SENS["深度/RGB-D + TF 位姿"] --> Q["NvbloxNode 队列与时间对齐"]
  Q --> MM["MultiMapper (TSDF 积分与衰减)"]
  MM --> ESDF["ESDF 更新与切片"]
  ESDF --> OUT["DistanceMapSlice / Costmap / 规划器"]
```

## 工程实践

- 先确认里程计/TF 全局位姿树的时间戳同步与频率匹配，再调 `integrate_depth_rate_hz`、`voxel_size` 与地图裁剪半径。
- `nvblox_examples_bringup/launch/` 提供 `realsense_example`、`zed_example`、`os1_example` 与 `isaac_sim_example` 等预设启动文件作为配置基准。

## 常见误区或局限

- **误区：替代 SLAM** — nvblox 偏 **局部稠密地图/代价**；全局定位仍需 VSLAM/LIO 等。
- **局限**：GPU 显存与传感器同步要求高；非 NVIDIA 平台不适用。

## 源码运行时序图

入口：`nvblox_examples_bringup/launch/realsense_example.launch.py`（其它传感器有同目录 `zed_example` / `os1_example` / `isaac_sim_example` 等 launch）；建图节点本体为 `nvblox_ros` 包的 `nvblox::NvbloxNode`（`nvblox_node_main.cpp`，或由 `perception/nvblox.launch.py` 以 ComposableNode 加载）。GPU 侧 TSDF/ESDF 积分在子模块 `nvblox_ros/nvblox_core`（`MultiMapper`/`Mapper`），该子模块未随本次浅克隆取得，图中只画到 `MultiMapper` 调用边界。

```mermaid
sequenceDiagram
    participant L as realsense_example.launch.py
    participant NL as perception/nvblox.launch.py add_nvblox
    participant N as nvblox_node.cpp NvbloxNode
    participant TF as transformer.cpp Transformer
    participant MM as MultiMapper (nvblox_core)
    participant PUB as LayerPublisher + 各 publisher
    L->>NL: include vslam 与 nvblox 子 launch，remappings 映射 camera_0/depth/image 等
    NL->>N: ComposableNode(plugin=nvblox::NvbloxNode) 加载 nvblox_base.yaml 与 nvblox_realsense.yaml 参数
    N->>N: 构造：initializeNvbloxNodeParams, advertiseTopics, advertiseServices, subscribeToTopics
    N->>MM: initializeMultiMapper 创建 MultiMapper(voxel_size, mapping_type, esdf_mode)
    N->>N: setupTimers 建立 tick 定时器
    Note over N: 深度/彩色订阅回调 depthImageCallback、colorImageCallback 只做 pushOntoQueue 入队
    loop 每个 tick (MutuallyExclusive 回调组)
        N->>N: processServiceRequestTaskQueue
        N->>TF: isPoseAvailable 检查时间戳位姿是否可得
        N->>TF: lookupTransformToGlobalFrame 读 TF 或 pose/transform 话题
        N->>MM: processDepthImage 按 integrate_depth_rate_hz 调 integrateDepth
        N->>MM: processColorImage 调 integrateColor
        N->>N: decayTsdf, clearMapOutsideOfRadiusOfLastKnownPose 按各自频率
        N->>MM: processEsdf 调 updateEsdf
        N->>PUB: sliceAndPublishEsdf 发布 DistanceMapSlice 与占据栅格
        N->>PUB: publishLayers 序列化并发布已订阅图层
    end
    Note over N: service 回调(save_ply/save_map/load_map/EsdfAndGradients)入队，由 tick 处理
```

图依据：NVIDIA-ISAAC-ROS/isaac_ros_nvblox@79654d2，读过 nvblox_examples/nvblox_examples_bringup/launch/{realsense_example,perception/nvblox}.launch.py、nvblox_ros/src/nvblox_node_main.cpp、nvblox_ros/src/lib/{nvblox_node,transformer}.cpp（nvblox_node.cpp 读了构造、订阅/发布/服务注册、tick、processDepthQueue、processEsdf、processDepthImage/processColorImage 相关段，未通读全部 1936 行）；nvblox_core 子模块未读。

## 参考来源

- [sources/repos/isaac_ros_nvblox.md](../../sources/repos/isaac_ros_nvblox.md)
- [NVIDIA-ISAAC-ROS/isaac_ros_nvblox](https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_nvblox)
- 源码核对（2026-11-02）：NVIDIA-ISAAC-ROS/isaac_ros_nvblox@79654d2，读过 nvblox_examples_bringup 的 realsense_example.launch.py 与 perception/nvblox.launch.py，nvblox_ros 的 nvblox_node_main.cpp、nvblox_node.cpp、transformer.cpp；时序图依据以上文件，未运行代码；nvblox_core 子模块未读。

## 关联页面

- [机器人自主探索](../tasks/autonomous-exploration.md) — 在线 TSDF/ESDF 可支撑探索地图与代价更新，全局定位和探索目标仍由其他模块负责。
- [Trajectory Optimization（轨迹优化）](../methods/trajectory-optimization.md) — ESDF 距离可作为轨迹避障代价输入，建图节点本身不替代求解器和动力学约束。

- [Isaac ROS Visual SLAM](./isaac-ros-visual-slam.md)
- [Navigation2](./navigation2.md)
- [OccAnyScene](./paper-occanyscene.md) — 学习型语义占据（离线/批式）；nvblox 是在线 TSDF/ESDF

## 推荐继续阅读

- [Isaac ROS Nvblox 文档](https://nvidia-isaac-ros.github.io/repositories/isaac_ros_nvblox/index.html)
