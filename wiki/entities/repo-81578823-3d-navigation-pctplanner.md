---
type: entity
status: complete
project_id: repo-81578823-3d-navigation-pctplanner
updated: '2026-12-10'
tags:
- repo
- github
summary: 81578823/3D_navigation_PCTplanner 的仓库级技术解析；记录其基于 FAST_LIO、PCT_planner 多层断层图规划与 TRON 1 轮足底盘桥接的 3D 室内楼梯导航流水线及验证边界。
code: https://github.com/81578823/3D_navigation_PCTplanner
repository_owner: 81578823
original:
- ../../sources/repos/repo-81578823-3d-navigation-pctplanner.md
sources:
- ../../sources/repos/repo-81578823-3d-navigation-pctplanner.md
related:
- ../methods/robot-navigation-workflow.md
- ../methods/robot-state-estimation-workflow.md
---

# 3D_navigation_PCTplanner 仓库详情 | 81578823/3D_navigation_PCTplanner

## 一句话定义

`81578823/3D_navigation_PCTplanner` 是面向轮足机器人 TRON 1 在室内与楼梯等三维多层场景部署的 ROS Noetic 导航集成仓库，组合了 FAST-LIO2 建图定位、PCT_planner 断层图三维路径规划与局部 Pure Pursuit 速度跟踪节点。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| PCT | Point Cloud Tomography | 将三维点云按高度切片构建多层可通行性与高程代价栅格的方法 |
| LIO | LiDAR-Inertial Odometry | 激光雷达与惯性测量单元紧耦合里程计（仓库内使用 `FAST_LIO` 与 `FAST_LIO_LOCALIZATION`） |
| PCD | Point Cloud Data | `FAST_LIO` 保存与 `tomography.py` 读取的三维点云地图文件格式 |
| ROS | Robot Operating System | 仓库采用的机器人中间件框架（指定 ROS Noetic） |

## 为什么重要

常规二维代价地图难以表达楼梯、上下错层与走廊跨层通行结构。该仓库将开源三维断层图规划器 `PCT_planner`、Livox Mid-360 的 `FAST_LIO` 建图/定位栈以及 LIMX TRON 1 的高层 WebSocket/ROS 控制接口串联为一套可实机落地的三维导航工作空间，清晰展示了“离线点云切片 → 在线重定位 → 全局多层轨迹优化 → 局部底盘速度跟踪”的工程边界。

## 核心机制与资料入口

仓库以 Catkin 工作空间组织（含 `src/` 与 `PCT_planner/` 两部分），核心流水线分为四段：

1. **激光惯性建图与定位（`src/FAST_LIO`、`src/FAST_LIO_LOCALIZATION`、`src/LiDAR_IMU_Init`）**：接入 Livox Mid-360 驱动（`livox_ros_driver2`）运行 `mapping_mid360.launch` 生成点云地图 `scans.pcd`；导航阶段改用 `localization_MID360.launch` 结合初始位姿发布重定位并输出 `/localization` 里程计。
2. **多层断层图构建（`PCT_planner/tomography/scripts/tomography.py`）**：读取 `rsc/pcd/` 下的 `.pcd` 点云，利用 `Tomogram` 与 CuPy 加速按高度步长 `slice_dh` 切片，生成包含可通行代价（`trav`）、梯度（`trav_gx`、`trav_gy`）、地面高程（`elev_g`）与顶面高程（`elev_c`）的 `.pickle` 断层图并发布多层 `PointCloud2` 话题用于 RViz 可视化。
3. **全局三维轨迹规划（`PCT_planner/planner/scripts/global_planner.py` & `planner_wrapper.py`）**：`TomogramPlanner.initPlanner` 基于层间代价差与高程差提取上下楼层网关（`gateway_up`/`gateway_dn`），传入 C++ 绑定的 `ele_planner.OfflineElePlanner`；`plan()` 调用 `a_star.Astar` 搜索跨层路径后经 `traj_opt.GPMPOptimizer`（支持五次多项式 `use_quintic`）优化得到三维轨迹，经 `/pct_path`（`nav_msgs/Path`）发布。
4. **局部跟踪与 TRON 1 底盘桥接（`local_planner.py` & `src/LIMX/odom_publisher.py`）**：`LocalPlanner` 以 10 Hz 周期根据 `/pct_path` 与 `/localization` 计算 Pure Pursuit 前瞻目标与限加速度 `Twist` 指令发布至 `/topic/limx/twist`；`odom_publisher.py` 则通过 `websocket-client` 连接 `ws://10.192.1.2:5000` 向机器人请求使能并转发 `/limx/wheel_odom` 与 `/limx/imu`。

### 项目流程

```mermaid
flowchart LR
    A["Livox Mid-360 + FAST_LIO 建图"] --> B["scans.pcd 点云地图"]
    B --> C["tomography.py 生成多层断层图 (.pickle)"]
    C --> D["global_planner.py + TomogramPlanner"]
    E["FAST_LIO_LOCALIZATION (/localization)"] --> D
    E --> F["local_planner.py (Pure Pursuit, 10 Hz)"]
    D -->|"/pct_path (Path)"| F
    F -->|"/topic/limx/twist"| G["TRON 1 High-Level SDK"]
    G <-->|"WebSocket (ws://10.192.1.2:5000)"| H["odom_publisher.py (/limx/wheel_odom, /limx/imu)"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant User as "RViz /clicked_point"
    participant GP as "global_planner.py (pct_planner)"
    participant TW as "TomogramPlanner (planner_wrapper.py)"
    participant CPP as "OfflineElePlanner (a_star / traj_opt)"
    participant LP as "LocalPlanner (local_planner.py)"
    participant Robot as "TRON 1 (/topic/limx/twist)"

    GP->>TW: loadTomogram(tomo_file) 读取 .pickle 并初始化多层地图与 gateway
    User->>GP: 发布 /clicked_point 与 /localization (Odometry)
    GP->>TW: plan(start_pos, end_pos, start_height, end_height)
    TW->>CPP: planner.plan(start_idx, end_idx) 与 GPMPOptimizer 优化
    CPP-->>TW: 返回路径矩阵与优化后高程/轨迹
    TW-->>GP: 返回 map 坐标系三维轨迹 traj_3d
    GP-->>LP: 发布 /pct_path (nav_msgs/Path)
    loop 10 Hz 控制循环
        LP->>LP: get_closest_point() 与 find_target_point()
        LP->>LP: calculate_velocity() 并限幅 MAX_ACCEL
        LP->>Robot: 发布 /topic/limx/twist (Twist)
    end
```

图依据：`PCT_planner/planner/scripts/global_planner.py`、`PCT_planner/planner/scripts/planner_wrapper.py` 与 `PCT_planner/planner/scripts/local_planner.py`。

## 工程实践

- **编译与动态库路径**：先执行 `catkin_make`，再进入 `PCT_planner/planner` 依次运行 `./build_thirdparty.sh` 与 `./build.sh`；运行规划器前需将内置 `gtsam-4.1.1/install/lib` 加入 `LD_LIBRARY_PATH`（仓库已内置 GTSAM 4.1.1 源码，Ceres 2.0.0 需按 README 源码编译安装）。
- **GPU 与 Python 环境约束**：README 指定 Ubuntu 20.04、ROS Noetic、Python >= 3.8、`numpy==1.21`、`open3d` 与 CUDA >= 11.7 对应的 `cupy-cuda11x`/`cupy-cuda12x`。
- **场景与坐标对齐**：`global_planner.py` 针对 `Spiral`/`Building`/`Plaza`/`Room`/`Stairs`/`Floor`/`Common` 预设了起点、终点与高度索引映射（`height2idx` 中存在固定缩放常数），实机切换新场地需核对 `tomography` 导出参数与机器人的 `base_link`/`base_footprint` TF 树；使用 `odom_publisher.py` 需将硬编码的 `ACCID = "WF_TRON1A_131"` 替换为实际设备序列号。

## 局限

- 本页是对固定提交 `6d1e3af` 的静态代码与文档核对，未执行 `catkin_make`、`./build.sh` 编译，也未连接 Mid-360 雷达或 TRON 1 硬件做仿真或实机运行验证。
- 仓库混合了顶层 `GPL-2.0` 许可证与多个第三方子包（如 `BSD` 许可的 `FAST_LIO` 系列及内置 `gtsam-4.1.1`），商业化集成前需单独核对各子模块许可证兼容性。
- `local_planner.py` 在 `path_callback` 收到新路径后会先同步发送 1 秒零速停车指令再切换路径，且速度规划仅使用二维平面（x, y）前瞻跟踪，楼梯步态与机身平衡完全依赖底层 TRON 1 SDK。

## 关联页面

- [robot-navigation-workflow](../methods/robot-navigation-workflow.md)
- [robot-state-estimation-workflow](../methods/robot-state-estimation-workflow.md)

## 参考来源

- [上游 GitHub](https://github.com/81578823/3D_navigation_PCTplanner)
- [核对的 README](https://github.com/81578823/3D_navigation_PCTplanner/blob/6d1e3af504c73ef4fd187acc5eb527f0cd112940/README.md)
- [global_planner.py](https://github.com/81578823/3D_navigation_PCTplanner/blob/6d1e3af504c73ef4fd187acc5eb527f0cd112940/PCT_planner/planner/scripts/global_planner.py)
- [planner_wrapper.py](https://github.com/81578823/3D_navigation_PCTplanner/blob/6d1e3af504c73ef4fd187acc5eb527f0cd112940/PCT_planner/planner/scripts/planner_wrapper.py)
- [local_planner.py](https://github.com/81578823/3D_navigation_PCTplanner/blob/6d1e3af504c73ef4fd187acc5eb527f0cd112940/PCT_planner/planner/scripts/local_planner.py)
- [档案与版本信息](../../sources/repos/repo-81578823-3d-navigation-pctplanner.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
