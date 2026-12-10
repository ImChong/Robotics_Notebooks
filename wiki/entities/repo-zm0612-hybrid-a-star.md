---
type: entity
status: complete
project_id: repo-zm0612-hybrid-a-star
updated: '2026-12-10'
tags:
- repo
- github
summary: zm0612/Hybrid_A_Star 的独立仓库级详情；基于 ROS1 Noetic 与 C++14 的 Hybrid A* 前端搜索、冗余倒车消除及 Ceres 后端轨迹优化实现。
code: https://github.com/zm0612/Hybrid_A_Star
repository_owner: zm0612
original:
- ../../sources/repos/repo-zm0612-hybrid-a-star.md
sources:
- ../../sources/repos/repo-zm0612-hybrid-a-star.md
related:
- ../methods/robot-navigation-workflow.md
- ../methods/robot-state-estimation-workflow.md
---

# Hybrid_A_Star 仓库详情 | zm0612/Hybrid_A_Star

## 一句话定义

`zm0612/Hybrid_A_Star` 是基于 ROS1 Noetic、Eigen3 与 Ceres Solver 实现的 C++14 Hybrid A* 车辆运动学路径搜索与后端轨迹平滑开源实现。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| ESDF | Euclidean Signed Distance Field | 欧氏带符号距离场，在 `HybridAStarFlow::BuildDistanceField` 中构建并供后端避障优化 |
| RS | Reeds-Shepp | 支持前进与倒车的非完整车辆解析曲线，用于接近终点时的 `AnalyticExpansions` |
| ROS | Robot Operating System | 机器人操作系统，本仓库基于 ROS1 Noetic (`roscpp`, `tf`, `map_server`, `rviz`) |
| TF | Transform Library | ROS 坐标变换广播机制，节点按轨迹点发布 `world -> ground_link` 变换驱动车辆模型 |

## 为什么重要

在狭窄泊车或无结构化规则场地中，标准栅格 A* 忽略车辆非完整运动学约束与最小转弯半径，难以直接生成可跟踪轨迹；而 DARPA 城市挑战赛提出的经典 Hybrid A* 原作未公开源码。该仓库不仅完整复现了带 Reeds-Shepp 启发式与前倒车扩展的前端搜索，还补全了冗余换挡尖点消除与基于带符号 ESDF、动态覆盖圆的多轮 Ceres 后端平滑管线及 Docker 一键运行环境，便于教学与工程二次开发。

## 核心机制与资料入口

- **前端运动学搜索（`HybridAStar`）**：以 `DynamicModel`（简化后轴中心自行车模型）对离散前轮转角与步长向前/向后扩展子节点（`GetNeighborNodes`）；采用 Bresenham 直线算法（`LineCheck`）沿矩形车身四条边框栅格做碰撞检测；启发函数 `ComputeH` 结合 L1 距离与近距离下的 `RSPath::Distance`，并在欧氏距离小于 `shot_distance_` 时尝试无碰撞 Reeds-Shepp 直线解析拼接（`AnalyticExpansions`），节点检索上限为 `200000` 次迭代。
- **后端轨迹清理与 Ceres 优化（`HybridAStarFlow::PostProcess`）**：当 `planner/enable_post_process` 开启时，先经 `InferGears` 推断各点前进/倒车挡位；随后由 `PathProcessor::RemoveRedundantReversals` 基于三圆覆盖碰撞模型折叠净航向变化小于 `opt_heading_tol` 且短于 `opt_min_segment_length` 的冗余微小倒车；最后在 `opt_num_passes` 轮循环内交替执行 `TrajectoryOptimizer::Optimize` 与 `PathProcessor::Resample`，联合惩罚二阶差分平滑项、参考路径偏差、带符号 ESDF 倒数障碍屏障（由实时航向确定的 `opt_num_circles` 覆盖圆）、曲率软约束与总弧长，并锁定起终点及换挡尖点同时在尖点附近按 `opt_cusp_taper_*` 衰减平滑权重。
- **ROS1 节点调度与容器化（`HybridAStarFlow`、`Dockerfile`）**：`app/run_hybrid_astar.cpp` 以 `10 Hz` 循环执行 `HybridAStarFlow::Run()`，订阅 `/map`、`/initialpose` 与 `/move_base_simple/goal`，同屏发布前端路径 `searched_path`、优化路径 `optimized_path`、搜索树 `searched_tree` 与车体包络 `vehicle_path` 至 RViz。仓库根目录 `Dockerfile` 与 `run_docker.sh` 封装了 `osrf/ros:noetic-desktop-full` 与 Ceres 编译环境。

### 规划管线流程

```mermaid
flowchart LR
  Map["/map 占用栅格 (map_server)"] --> Init["HybridAStar::Init + ESDF::Build"]
  Poses["RViz /initialpose 与 /move_base_simple/goal"] --> Search["HybridAStar::Search (前向/后向离散扩展 + RSPath)"]
  Search --> RawPath["原始路径 (searched_path)"]
  RawPath --> Reversal["PathProcessor::RemoveRedundantReversals (消除短冗余倒车)"]
  Init --> Optim
  Reversal --> Optim["TrajectoryOptimizer::Optimize (Ceres + ESDF 覆盖圆, 多轮重采样)"]
  Optim --> Out["发布 optimized_path / vehicle_path 与 world->ground_link TF"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  actor User as "用户 (RViz / roslaunch)"
  participant Node as "run_hybrid_astar (app/run_hybrid_astar.cpp)"
  participant Flow as "HybridAStarFlow"
  participant Searcher as "HybridAStar"
  participant Proc as "PathProcessor & TrajectoryOptimizer"

  User->>Node: "roslaunch hybrid_a_star run_hybrid_a_star.launch"
  Node->>Flow: "构造 HybridAStarFlow(nh) 并 10 Hz 调用 Run()"
  Flow->>Searcher: "首次收到 /map 后 Init()、SetObstacle() 并 BuildDistanceField()"
  User->>Flow: "在 RViz 设定 2D Pose Estimate 与 2D Nav Goal"
  Flow->>Searcher: "Search(start_state, goal_state)"
  Searcher->>Searcher: "openset_ 扩展 GetNeighborNodes() + LineCheck() + AnalyticExpansions()"
  Searcher-->>Flow: "返回 GetPath() 原始路径"
  Flow->>Flow: "PublishPath(searched_path)"
  Flow->>Proc: "PostProcess(): InferGears -> RemoveRedundantReversals -> 多轮 Ceres Optimize + Resample"
  Proc-->>Flow: "返回 optimized_path"
  Flow->>User: "发布 optimized_path / vehicle_path / searched_tree 并广播 TF"
```

图依据：基于提交 `23ff793d19b1cd4cc2aa30efd9235c13a8f6a543` 的 [`app/run_hybrid_astar.cpp`](https://github.com/zm0612/Hybrid_A_Star/blob/23ff793d19b1cd4cc2aa30efd9235c13a8f6a543/app/run_hybrid_astar.cpp)、[`src/hybrid_a_star_flow.cpp`](https://github.com/zm0612/Hybrid_A_Star/blob/23ff793d19b1cd4cc2aa30efd9235c13a8f6a543/src/hybrid_a_star_flow.cpp) 与 [`src/hybrid_a_star.cpp`](https://github.com/zm0612/Hybrid_A_Star/blob/23ff793d19b1cd4cc2aa30efd9235c13a8f6a543/src/hybrid_a_star.cpp) 源码通读。

## 工程实践

- **编译与运行方式**：支持原生 ROS1 Noetic（需安装 `ros-noetic-costmap-*`、`ros-noetic-map-server`、`ros-noetic-tf`、`libeigen3-dev`、`libgoogle-glog-dev`、`libceres-dev` 并以 `catkin_make` 编译），也支持通过 `./run_docker.sh` 在容器内通过 X11 启动 RViz；切换测试地图只需修改 `maps/map.yaml` 的 `image` 字段。
- **关键参数耦合约束**：`HybridAStar` 构造函数包含 `CHECK_EQ` 断言要求 `segment_length_discrete_num * move_step_size == segment_length`；`launch/run_hybrid_a_star.launch` 将全套前端运动学参数与 `planner/opt_*` 后端权重、安全裕度及尖点冻结区暴露给参数服务器，且 `docs/launch参数说明.md` 提供参数调节说明。
- **实现细节提示**：`HybridAStar::Init` 内硬编码默认车体尺寸 `SetVehicleShape(4.7, 2.0, 1.3)` 与 `HybridAStarFlow` 成员变量 `vehicle_length_=4.7, vehicle_width_=2.0, rear_axle_dist_=1.3` 一致（而 `PublishVehiclePath` 可视化时传入了 `(4.0, 2.0)`）；此外 `HybridAStar::Search` 中更新 `IN_OPENSET` 节点处保留了 `/// TODO: This will cause a memory leak` 注释提示旧节点指针未释放。

## 局限

- 本条目为针对提交 `23ff793d` 的静态源码通读与配置核对，未实际构建 Docker 镜像、`catkin_make` 编译或运行规划基准测试。
- 规划器假定静态 2D 占用栅格地图与固定矩形车身轮廓，起终点若距离障碍物过近会直接触发碰撞检测导致无解。
- GitHub API 将仓库许可字段标为 `NOASSERTION`，但仓库根目录 `LICENSE` 文件正文及 `package.xml` 均明确声明为 3-clause BSD 许可（Copyright 2022 Zhang Zhimeng）。

## 关联页面

- [robot-navigation-workflow](../methods/robot-navigation-workflow.md)
- [robot-state-estimation-workflow](../methods/robot-state-estimation-workflow.md)

## 参考来源

- [上游 GitHub](https://github.com/zm0612/Hybrid_A_Star)
- [核对的 README](https://github.com/zm0612/Hybrid_A_Star/blob/23ff793d19b1cd4cc2aa30efd9235c13a8f6a543/readme.md)
- [src/hybrid_a_star_flow.cpp](https://github.com/zm0612/Hybrid_A_Star/blob/23ff793d19b1cd4cc2aa30efd9235c13a8f6a543/src/hybrid_a_star_flow.cpp)
- [src/hybrid_a_star.cpp](https://github.com/zm0612/Hybrid_A_Star/blob/23ff793d19b1cd4cc2aa30efd9235c13a8f6a543/src/hybrid_a_star.cpp)
- [launch/run_hybrid_a_star.launch](https://github.com/zm0612/Hybrid_A_Star/blob/23ff793d19b1cd4cc2aa30efd9235c13a8f6a543/launch/run_hybrid_a_star.launch)
- [档案与版本信息](../../sources/repos/repo-zm0612-hybrid-a-star.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
