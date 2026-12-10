---
type: entity
status: complete
project_id: repo-hkust-aerial-robotics-fiesta
updated: '2026-12-10'
tags:
- repo
- github
summary: HKUST-Aerial-Robotics/FIESTA 的独立仓库级详情；IROS 2019 面向空中机器人在线运动规划的高速增量式欧氏距离场（ESDF）建图系统。
code: https://github.com/HKUST-Aerial-Robotics/FIESTA
repository_owner: HKUST-Aerial-Robotics
original:
- ../../sources/repos/repo-hkust-aerial-robotics-fiesta.md
sources:
- ../../sources/repos/repo-hkust-aerial-robotics-fiesta.md
related:
- ../methods/robot-navigation-workflow.md
- ../methods/trajectory-optimization.md
---

# FIESTA 仓库详情 | HKUST-Aerial-Robotics/FIESTA

## 一句话定义

`HKUST-Aerial-Robotics/FIESTA` 是 IROS 2019 论文《FIESTA: Fast Incremental Euclidean Distance Fields for Online Motion Planning of Aerial Robots》对应的开源 ROS C++17 实现，用于在无人机在线轨迹规划中实时增量维护全局或局部欧氏符号距离场（ESDF）。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| ESDF | Euclidean Signed Distance Field | 供规划器快速查询障碍物距离与梯度的欧氏符号距离场 |
| BFS | Breadth-First Search | 在体素网格中由更新队列触发的广度优先距离传播框架 |
| ROS | Robot Operating System | `test_fiesta` 节点订阅传感器与发布地图的中间件 |
| PCL | Point Cloud Library | 仓库处理点云输入类型依赖的 C++ 点云库（1.7） |

## 为什么重要

空中机器人高速自主飞行需要规划器实时查询任意三维位置到最近障碍物的距离及梯度，而传统从头重建或 Voxblox 类全局 ESDF 更新在局部环境变化时往往成为计算瓶颈。FIESTA 将障碍物新增与删除拆分为两个独立更新队列，并利用双向链表（`InsertIntoList` / `DeleteFromList`）跟踪每个体素的最近障碍物索引，在 BFS 传播阶段只重算受影响体素，显著降低了单帧更新延迟。

## 核心机制与资料入口

仓库结构紧凑，以 ROS 功能包 `fiesta`（编译生成 `test_fiesta` 节点）提供完整建图实现：

1. **模板化传感器与位姿接入（`include/Fiesta.h`、`test/test_fiesta.cpp`）**：`Fiesta<DepthMsgType, PoseMsgType>` 支持订阅深度图（`sensor_msgs::Image`）或点云（`sensor_msgs::PointCloud2`）以及多种位姿消息（`PoseStamped`、`Odometry`、`TransformStamped`），在 `test_fiesta.cpp` 中实例化为点云 + `TransformStamped` 并由 `launch/*.launch` 进行话题重映射。
2. **光线投射与概率栅格维护（`src/raycast.cpp`、`src/ESDFMap.cpp`）**：通过三维 DDA 网格光线步进算法更新射线穿过体素的占用/空闲概率（`p_hit`、`p_miss`、`p_min`、`p_max`、`p_occ`），并支持编译期宏切换数组模式或哈希表模式（`HASH_TABLE`）存储。
3. **双队列 + 双向链表增量 ESDF（`src/ESDFMap.cpp`）**：`ESDFMap` 维护体素链表头尾指针（`head_`、`prev_`、`next_`）与新增/删除队列（`set_occ_`、`set_free_`），由 `UpdateEsdfEvent` 定时器触发增量距离传播，并按参数 `visualize_every_n_updates` 发布占用栅格和二维高度切片 Marker 至 RViz。

### 项目流程

```mermaid
flowchart LR
    A["深度图或点云 + 相机位姿消息"] --> B["时间同步与深度滤波 (Fiesta)"]
    B --> C["3D DDA 光线投射 (raycast.cpp)"]
    C --> D["更新占用状态并写入新增/删除队列"]
    D --> E["双向链表与 BFS 增量传播 (ESDFMap)"]
    E --> F["发布 ESDF 切片与占用可视化 (RViz)"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant Main as "test_fiesta.cpp (main)"
    participant Node as "fiesta::Fiesta"
    participant Ray as "raycast.cpp (Raycast)"
    participant Map as "ESDFMap"
    participant RViz as "ROS Publisher / RViz"

    Main->>Node: "实例化 Fiesta(node) 并读取 launch 参数"
    par "消息回调"
        Node->>Node: "DepthCallback() 与 PoseCallback() 入队"
        Node->>Node: "SynchronizationAndProcess() 同步帧并做深度转换"
        Node->>Ray: "RaycastMultithread() 执行射线体素更新"
        Ray->>Map: "记录 set_occ_ 与 set_free_ 变更体素"
    and "定时 ESDF 更新"
        Node->>Map: "UpdateEsdfEvent() 触发双向链表维护与 BFS 传播"
        Map-->>RViz: "Visualization() 发布占用与切片 Marker"
    end
```

> 图依据：`test/test_fiesta.cpp`、`include/Fiesta.h`、`src/ESDFMap.cpp` 与 `launch/cow_and_lady.launch`。

## 工程实践

- **C++17 编译要求**：`CMakeLists.txt` 强制指定 `-std=c++17`、`RELEASE` 与 `-O3`，且要求 Eigen3、PCL 1.7、OpenCV 与 ROS catkin（如 `cv_bridge`）。
- **数组与哈希表模式切换**：`launch/demo.launch` 与 `launch/cow_and_lady.launch` 同时给出哈希表参数（`reserved_size`）与数组边界参数（`lx/ly/lz` 至 `rx/ry/rz`）；注释特别提醒若启用哈希表模式需保持 `ray_cast_num_thread` 为 `0`。
- **数据集回放入口**：README 提供 `cow_and_lady.launch` 与 Voxblox `data.bag` 联动示例，若切换为 `demo.launch` 则默认重映射 `/camera/depth/image_rect_raw` 与 `/vins_estimator/camera_pose`。
- **MIT 许可**：`LICENSE` 与 `package.xml` 均标明为 MIT 协议。

## 局限

本文档仅在固定提交 `d01ce1b` 对源码、构建文件与启动配置进行静态核对，未执行 `catkin_make` 编译或 `cow_and_lady.launch` 实际包回放测试；建图精度与耗时高度依赖位姿同步精度及 `resolution`、射线截断参数配置，静态核对不替代实机飞行避障验证。

## 关联页面

- [robot-navigation-workflow](../methods/robot-navigation-workflow.md)
- [trajectory-optimization](../methods/trajectory-optimization.md)

## 参考来源

- [上游 GitHub](https://github.com/HKUST-Aerial-Robotics/FIESTA)
- [核对的 README](https://github.com/HKUST-Aerial-Robotics/FIESTA/blob/d01ce1b4602340a417a68ec7bb5f6b5a6790207e/README.md)
- [核心类定义 Fiesta.h](https://github.com/HKUST-Aerial-Robotics/FIESTA/blob/d01ce1b4602340a417a68ec7bb5f6b5a6790207e/include/Fiesta.h)
- [ESDF 地图实现 ESDFMap.cpp](https://github.com/HKUST-Aerial-Robotics/FIESTA/blob/d01ce1b4602340a417a68ec7bb5f6b5a6790207e/src/ESDFMap.cpp)
- [示例启动配置 cow_and_lady.launch](https://github.com/HKUST-Aerial-Robotics/FIESTA/blob/d01ce1b4602340a417a68ec7bb5f6b5a6790207e/launch/cow_and_lady.launch)
- [档案与版本信息](../../sources/repos/repo-hkust-aerial-robotics-fiesta.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
