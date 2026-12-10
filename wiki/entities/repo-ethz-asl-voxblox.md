---
type: entity
status: complete
project_id: repo-ethz-asl-voxblox
updated: '2026-12-10'
tags:
- repo
- github
summary: ethz-asl/voxblox 的独立仓库级详情；基于 CPU 体素哈希层的增量式 TSDF 与 ESDF 三维地图构建库及其 ROS1 节点封装。
code: https://github.com/ethz-asl/voxblox
repository_owner: ethz-asl
original:
- ../../sources/repos/repo-ethz-asl-voxblox.md
sources:
- ../../sources/repos/repo-ethz-asl-voxblox.md
related:
- ../methods/visual-3d-reconstruction.md
- ../methods/robot-visual-perception.md
---

# voxblox 仓库详情 | ethz-asl/voxblox

## 一句话定义

`ethz-asl/voxblox` 是纯 CPU、面向机器人实时建图与轨迹规划的三维体素符号距离场（TSDF/ESDF）开源库与 ROS1 接口包，核心特点是可直接从增量更新的 TSDF 实时推导欧氏符号距离场（ESDF）。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| TSDF | Truncated Signed Distance Field | 截断符号距离场，融合深度点云并提取表面网格的基础体素层 |
| ESDF | Euclidean Signed Distance Field | 欧氏符号距离场，为无人机/移动机器人避障规划提供全局距离与梯度查询 |
| EDT | Euclidean Distance Transform | 欧氏距离变换，本库在已有 TSDF 更新位基础上增量传播构建 ESDF |
| ICP | Iterative Closest Point | 迭代最近点配准，`TsdfServer` 可选开启 `enable_icp_` 对里程计位姿微调 |

## 为什么重要

机载微型飞行器（MAV）等平台通常受限于算力与功耗，难以部署依赖 GPU 的稠密重建方案，但路径规划器又需要连续且覆盖自由空间的全局距离场（ESDF）。`ethz-asl/voxblox`（IROS 2017 论文官方仓库）采用基于哈希块（`Block`/`Layer`）的动态体素存储与增量式 ESDF 传播机制，在纯 CPU 上实现实时表面重建与规划可用的距离场更新，成为机器人三维体素建图与避障规划领域的标准基础设施之一。

## 核心机制与资料入口

全仓由 4 个 Catkin 包组成：
- **`voxblox`（核心算法库）**：完全不依赖 ROS 通信，定义 `Layer` / `Block` 哈希体素数据结构与 `TsdfVoxel`、`EsdfVoxel` 等体素类型；包含 `TsdfIntegratorBase`（含单线程/多线程积分策略）、`EsdfIntegrator` / `EsdfOccIntegrator`、`MeshIntegrator`（Marching Cubes 网格提取，源码注释说明派生自 OpenChisel）、`ICP` 点云配准、Protobuf 序列化（`Layer.proto`/`Block.proto`）以及体素真值误差评估工具 `evaluation_utils.cc`。
- **`voxblox_ros`（ROS1 节点封装）**：以 `TsdfServer` 为基类维护点云与自由空间点云订阅队列（`pointcloud_sub_`、`freespace_pointcloud_sub_`）、`Transformer`（支持 TF 或外部 `transform` 话题）、可选 ICP 修正、`MeshIntegrator` 定时网格刷新及地图存取服务（`.vxblx` 文件）；`EsdfServer` 继承 `TsdfServer`，额外维护 `esdf_map_` 与 `esdf_integrator_`，通过 `updateEsdfEvent` 定时器或 `generate_esdf` 服务只重算 TSDF 发生变化的体素块，并发布 `esdf_pointcloud`、切片（`esdf_slice`）、可通行区域（`traversable`）与完整 `voxblox_msgs::Layer`。
- **`voxblox_msgs` 与 `voxblox_rviz_plugin`**：定义 `Block.msg`、`Layer.msg`、`Mesh.msg`、`FilePath.srv` 等 ROS 接口及用于在 RViz 中渲染增量网格的 `VoxbloxMeshDisplay` 插件。

### 项目流程

```mermaid
flowchart LR
  PC["深度点云 (PointCloud2) <br/>+ 位姿 (TF / transform)"] --> TFQ["Transformer 位姿对齐<br/>与消息排队"]
  TFQ --> TSDF["TsdfIntegrator 融合<br/>更新 TSDF 体素层"]
  TSDF --> MESH["MeshIntegrator<br/>提取 Marching Cubes 网格"]
  TSDF -->|"增量更新标记位"| ESDF["EsdfIntegrator<br/>增量/批量推导 ESDF 层"]
  ESDF --> PUB["发布 ESDF 点云 / 切片 / Layer<br/>或供规划器查询"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant Launch as "cow_and_lady_dataset.launch"
  participant Node as "esdf_server_node / tsdf_server_node"
  participant Server as "EsdfServer (继承 TsdfServer)"
  participant Tf as "Transformer"
  participant TsdfInt as "TsdfIntegrator"
  participant EsdfInt as "EsdfIntegrator"
  Launch->>Node: "加载参数并重映射 pointcloud / transform"
  Node->>Server: "构造 EsdfServer(nh, nh_private) 并 ros::spin()"
  loop "点云回调与定时更新"
    Server->>Server: "insertPointcloud() 入队"
    Server->>Tf: "getNextPointcloudFromQueue() 查询 T_G_C"
    Server->>TsdfInt: "integratePointcloud(T_G_C, ptcloud_C, colors)"
    Server->>Server: "updateMeshEvent 触发 updateMesh() 生成网格"
    Server->>EsdfInt: "updateEsdfEvent 触发 updateEsdf() 增量更新距离场"
    Server-->>Launch: "发布 mesh / esdf_slice / esdf_map"
  end
```

*图依据：基于 `voxblox_ros/CMakeLists.txt`、`voxblox_ros/src/esdf_server_node.cc`、`voxblox_ros/include/voxblox_ros/tsdf_server.h`、`voxblox_ros/include/voxblox_ros/esdf_server.h` 与 `voxblox_ros/launch/cow_and_lady_dataset.launch` 源码整理。*

## 工程实践

- **编译与依赖**：使用 ROS1 `catkin` + `catkin_simple` 构建（C++14），`voxblox/package.xml` 声明依赖 `eigen_catkin`、`eigen_checks`、`gflags_catkin`、`glog_catkin`、`minkindr` 与 `protobuf_catkin`；`voxblox_ros` 另依赖 `cv_bridge`、`pcl_ros`、`minkindr_conversions`、`interactive_markers` 等。
- **典型启动与评测入口**：`voxblox_ros/launch/` 提供 `cow_and_lady_dataset.launch`、`euroc_dataset.launch`、`kitti_dataset.launch`、`rgbd_dataset.launch` 及 `sim.launch`；评估可执行文件 `voxblox_eval`（对应 `launch/eval/eval_*.launch`）通过 `evaluation_utils.cc` 对比导出的 `.vxblx` 地图与真值 `.ply` 网格，并支持忽略表面后方体素的多种评估模式（如 `kIgnoreErrorBehindAllSurfaces`）。
- **扩展阅读生态**：仓库 `README.md` 明确提示，若需要稀疏拓扑骨架化或 MAV 轨迹规划，需配合使用 `ethz-asl/mav_voxblox_planning`；若需从网格/Gazebo 生成真值距离场，可配合 `ethz-asl/voxblox_ground_truth`。

## 局限

- 本页是对提交 `c8066b04` 的静态源码与配置文件核对，未实际执行 `catkin build` 编译、数据集 bag 回放或 `voxblox_eval` 精度评测。
- 仓库封装基于 ROS1（`roscpp`、`catkin_simple`、`tf`），未直接提供原生 ROS2 `ament_cmake` 节点实现。

## 关联页面

- [visual-3d-reconstruction](../methods/visual-3d-reconstruction.md)
- [robot-visual-perception](../methods/robot-visual-perception.md)

## 参考来源

- [上游 GitHub](https://github.com/ethz-asl/voxblox)
- [核对的 README](https://github.com/ethz-asl/voxblox/blob/c8066b04075d2fee509de295346b1c0b788c4f38/README.md)
- [ROS 节点头文件 tsdf_server.h](https://github.com/ethz-asl/voxblox/blob/c8066b04075d2fee509de295346b1c0b788c4f38/voxblox_ros/include/voxblox_ros/tsdf_server.h)
- [ROS 节点头文件 esdf_server.h](https://github.com/ethz-asl/voxblox/blob/c8066b04075d2fee509de295346b1c0b788c4f38/voxblox_ros/include/voxblox_ros/esdf_server.h)
- [构建脚本 voxblox_ros/CMakeLists.txt](https://github.com/ethz-asl/voxblox/blob/c8066b04075d2fee509de295346b1c0b788c4f38/voxblox_ros/CMakeLists.txt)
- [档案与版本信息](../../sources/repos/repo-ethz-asl-voxblox.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
