# 81578823/3D_navigation_PCTplanner：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/81578823/3D_navigation_PCTplanner
- **入库日期：** 2026-12-10
- **核对范围：** 固定提交 `6d1e3af504c73ef4fd187acc5eb527f0cd112940` 下的 `README.md`、`PCT_planner/tomography/scripts/tomography.py`、`PCT_planner/planner/scripts/global_planner.py`、`PCT_planner/planner/scripts/planner_wrapper.py`、`PCT_planner/planner/scripts/local_planner.py`、`src/LIMX/odom_publisher.py` 与 `src/FAST_LIO/package.xml`、`src/FAST_LIO_LOCALIZATION/package.xml`、`src/LiDAR_IMU_Init/package.xml`。
- **通读：** 已完成
- **核对的提交：** `6d1e3af504c73ef4fd187acc5eb527f0cd112940`
- **README：** https://github.com/81578823/3D_navigation_PCTplanner/blob/6d1e3af504c73ef4fd187acc5eb527f0cd112940/README.md
- **维护方短描述：** 3D navigation in the room and on the stairs
- **文档段落：** 入门指引
- **核对结论：** 该仓库面向 ROS Noetic（Ubuntu 20.04）下的轮足机器人 TRON 1 室内与楼梯三维导航部署，集成了 Livox Mid-360 建图定位（`FAST_LIO`、`FAST_LIO_LOCALIZATION`、`LiDAR_IMU_Init`）、点云多层切片断层图构建（`tomography.py`）与三维轨迹规划（`global_planner.py` 调用 `TomogramPlanner` 封装 C++ `ele_planner.OfflineElePlanner` 与 `a_star`/`traj_opt`）。局部跟踪节点 `local_planner.py` 订阅 `/pct_path` 与 `/localization` 后按 Pure Pursuit 计算线速度与角速度并向 `/topic/limx/twist` 发布 `Twist` 指令，`src/LIMX/odom_publisher.py` 通过 WebSocket（`ws://10.192.1.2:5000`）向 TRON 1 请求里程计与 IMU 并桥接为 `/limx/wheel_odom` 与 `/limx/imu`。仓库顶层许可证为 `GPL-2.0`，同时包含 BSD 协议的 `FAST_LIO` 等三方包与预编译/源码依赖（CuPy、Open3D、Ceres 2.0.0、GTSAM 4.1.1）。

## 已核对的关键文件

- [PCT_planner/tomography/scripts/tomography.py](https://github.com/81578823/3D_navigation_PCTplanner/blob/6d1e3af504c73ef4fd187acc5eb527f0cd112940/PCT_planner/tomography/scripts/tomography.py)
- [PCT_planner/planner/scripts/global_planner.py](https://github.com/81578823/3D_navigation_PCTplanner/blob/6d1e3af504c73ef4fd187acc5eb527f0cd112940/PCT_planner/planner/scripts/global_planner.py)
- [PCT_planner/planner/scripts/planner_wrapper.py](https://github.com/81578823/3D_navigation_PCTplanner/blob/6d1e3af504c73ef4fd187acc5eb527f0cd112940/PCT_planner/planner/scripts/planner_wrapper.py)
- [PCT_planner/planner/scripts/local_planner.py](https://github.com/81578823/3D_navigation_PCTplanner/blob/6d1e3af504c73ef4fd187acc5eb527f0cd112940/PCT_planner/planner/scripts/local_planner.py)
- [src/LIMX/odom_publisher.py](https://github.com/81578823/3D_navigation_PCTplanner/blob/6d1e3af504c73ef4fd187acc5eb527f0cd112940/src/LIMX/odom_publisher.py)
