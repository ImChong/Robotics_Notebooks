---
type: entity
status: complete
project_id: repo-2473o-pct-planner
updated: '2026-12-10'
tags:
- repo
- github
summary: 2473o/PCT_planner 的独立仓库级详情；基于点云断层重建（Point Cloud Tomography）的多层三维全局导航框架及其 ROS 2 Humble 适配分支，记录模块结构、构建与运行入口、工程要点与静态核对边界。
code: https://github.com/2473o/PCT_planner
repository_owner: 2473o
original:
- ../../sources/repos/repo-2473o-pct-planner.md
sources:
- ../../sources/repos/repo-2473o-pct-planner.md
related:
- ../methods/robot-navigation-workflow.md
- ../methods/robot-state-estimation-workflow.md
---

# PCT_planner 仓库详情 | 2473o/PCT_planner

## 一句话定义

`2473o/PCT_planner` 是基于点云断层重建（Point Cloud Tomography）的多层三维结构全局导航规划器，本仓库为面向 `Ubuntu 22.04` 与 `ROS 2 Humble` 的适配版本（默认分支 `feat/ros2pkg`）。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| PCT | Point Cloud Tomography | 点云断层重建，将三维点云切片表示为多层可通行高程与代价场 |
| PCD | Point Cloud Data | 离线地图点云文件格式，作为断层地图构建的输入 |
| GTSAM | Georgia Tech Smoothing and Mapping | 因子图与平滑建图优化库，用于高程/轨迹优化模块 |
| OSQP | Operator Splitting Quadratic Program | 稀疏二次规划求解器，用于样条轨迹平滑求解 |

## 为什么重要

在多层建筑、螺旋立交与室内外坡道等复杂三维结构中，传统单层 2D 代价地图无法区分上下重叠通道。`PCT_planner` 将环境点云切分为多层断层切片并构建层间通道（gateway），配合 Python/C++ 混合规划器实现三维多层全局路径生成。记录该特定分支（`2473o/PCT_planner`）可明确区分其 ROS 2 包封装及 `CUDA 12.8` / `gtsam 4.2` / `osqp 1.0.0` / `pcl 1.15.1` 依赖组合与原始 ROS 1 上游仓的差异。

## 核心机制与资料入口

仓库采用三包协同结构：

1. **点云断层重建模块（`tomography/`）**：`ament_python` 包，主节点为 `tomography_node`（[`tomography/tomography/tomography_node.py`](https://github.com/2473o/PCT_planner/blob/2a8dbe39540970b3cdb6bad7ffd568b57bb20752/tomography/tomography/tomography_node.py)），按 `scene_name` 动态加载 `tomography.config.scene_<name>` 配置与 `Tomogram` 核心类，读取 PCD 点云并通过 CuPy GPU 核函数构建多层可通行性、梯度与地面/顶棚高程切片，发布 `PointCloud2` 消息并导出 `.pickle` 断层文件。
2. **三维路径规划与轨迹优化模块（`pct_planner/`）**：`ament_cmake` + `ament_cmake_python` 包，将 C++ 实现的 `a_star`、`ele_planner`（`OfflineElePlanner`）、`map_manager`（`DenseElevationMap`）与 `traj_opt`（含 GPMP 因子图优化与 OSQP 样条平滑）通过 `pybind11` 暴露给 Python。`PCTPlanner` 节点通过 `TomogramPlanner` 加载 `.pickle` 断层、计算层间 `gateway`（`+2` 上行 / `-2` 下行）并发布 `nav_msgs/Path` 到 `/pct_path`。
3. **场景资源模块（`tomogram_rsc/`）**：存放示例 PCD 压缩包（`Spiral` / `Building` / `Plaza`）、`rviz2` 配置与断层缓存。

### 项目流程

```mermaid
flowchart LR
    PCD["PCD 点云地图 (tomogram_rsc)"] -->|"tomography_node + Tomogram"| Tomo["多层断层切片 (.pickle: trav / elev_g / elev_c)"]
    Tomo -->|"TomogramPlanner.loadTomogram()"| GW["层间通道判定 (gateway) 与 OfflineElePlanner 初始化"]
    GW -->|"a_star + ele_planner + traj_opt (pybind11 C++)"| Path["三维平滑轨迹 (/pct_path)"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant Launch as "ros2 launch (planner.launch.py)"
    participant Node as "PCTPlanner (planner_node.py)"
    participant Wrapper as "TomogramPlanner (planner_wrapper.py)"
    participant Bind as "ele_planner.OfflineElePlanner (pybind11)"
    participant ROS as "ROS 2 Topic (/pct_path)"

    Launch->>Node: 启动节点并传入参数 rsg_root, scene_name
    Node->>Node: configure_scene(scene_name) 确定 tomo_file 与起终点
    Node->>Wrapper: TomogramPlanner(cfg, rsg_root)
    Node->>Node: pct_plan()
    Node->>Wrapper: loadTomogram(tomo_file)
    Wrapper->>Wrapper: 读取 pickle 切片并计算 gateway 上下层连通标记
    Wrapper->>Bind: init_map(res, n_slice, trav, elev_g, elev_c, gateway)
    Node->>Wrapper: plan(start_pos, end_pos)
    Wrapper->>Bind: 执行图搜索与轨迹优化生成 traj_3d
    Bind-->>Wrapper: 返回三维轨迹数组
    Wrapper-->>Node: 返回 traj_3d
    Node->>ROS: path_pub.publish(traj2ros(traj_3d))
```

*图依据：`pct_planner/launch/planner.launch.py`、`pct_planner/pct_planner/planner_node.py` 与 `pct_planner/pct_planner/planner_wrapper.py`。*

## 工程实践

- **第三方库编译顺序**：`build_3rdparty.sh` 使用 CMake + Ninja 依次构建 `cJSON-1.7.19`、`gtsam-4.2`、`osqp-1.0.0` 与 `pcl-1.15.1`（PCL 依赖 cJSON）；运行前需确保 `.venv` 与 `install/setup.bash` 环境变量已按 `launch_tomography.sh` / `launch_pct_planner_node.sh` 正确加载。
- **场景与参数传递**：`planner.launch.py` 默认将 `tomogram_rsc` 共享目录作为 `rsg_root`，默认场景为 `Plaza`，可选 `Spiral` 或 `Building`；规划起点与终点在 `PCTPlanner.configure_scene()` 中按场景硬编码，接入实际机器人导航时需改为外部目标话题订阅。
- **GPU 依赖边界**：断层重建依赖 CUDA 与 `CuPy`；README 正文部分指令仍沿用 ROS 1 示例路径（`tomography/scripts/tomography.py`、`planner/scripts/plan.py`），在 ROS 2 分支应以 `launch_tomography.sh` 与 `launch_pct_planner_node.sh` 为准。

## 局限

- 本页基于固定提交 `2a8dbe395409` 的静态源码与文档核对，未在本环境安装 ROS 2 / CUDA 依赖，也未运行断层构建、规划器求解或仿真验证。
- 许可声明存在跨文件差异：根目录 `LICENSE` 与 `README.md` 声明源码采用 GPLv2（商业使用需联系作者），但 `tomogram_rsc/package.xml` 声明 `Apache-2.0`，`pct_planner/package.xml` 与 `tomography/package.xml` 仍为 `TODO: License declaration`。

## 关联页面

- [robot-navigation-workflow](../methods/robot-navigation-workflow.md)
- [robot-state-estimation-workflow](../methods/robot-state-estimation-workflow.md)

## 参考来源

- [上游 GitHub](https://github.com/2473o/PCT_planner)
- [核对的 README](https://github.com/2473o/PCT_planner/blob/2a8dbe39540970b3cdb6bad7ffd568b57bb20752/README.md)
- [planner_node.py](https://github.com/2473o/PCT_planner/blob/2a8dbe39540970b3cdb6bad7ffd568b57bb20752/pct_planner/pct_planner/planner_node.py)
- [planner_wrapper.py](https://github.com/2473o/PCT_planner/blob/2a8dbe39540970b3cdb6bad7ffd568b57bb20752/pct_planner/pct_planner/planner_wrapper.py)
- [tomography_node.py](https://github.com/2473o/PCT_planner/blob/2a8dbe39540970b3cdb6bad7ffd568b57bb20752/tomography/tomography/tomography_node.py)
- [档案与版本信息](../../sources/repos/repo-2473o-pct-planner.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
