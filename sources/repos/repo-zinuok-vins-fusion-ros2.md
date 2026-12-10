# zinuok/VINS-Fusion-ROS2：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/zinuok/VINS-Fusion-ROS2
- **入库日期：** 2026-12-10
- **核对范围：** 上游仓主页、`README.md`、`camera_models/package.xml`、`vins/package.xml`、`global_fusion/package.xml`、`vins/launch/euroc.launch.py`、`vins/src/rosNodeTest.cpp`、`vins/src/estimator/estimator.h`、`vins/src/estimator/estimator.cpp` 与 `global_fusion/src/globalOptNode.cpp`（提交 `72023bc5d2`）。
- **通读：** 已完成
- **核对的提交：** `72023bc5d2abb14faa4c02a5c040d84f996b587a`
- **README：** https://github.com/zinuok/VINS-Fusion-ROS2/blob/72023bc5d2abb14faa4c02a5c040d84f996b587a/README.md
- **维护方短描述：** ROS2 version of VINS-Fusion
- **文档段落：** 入门指引
- **核对结论：** 该仓库是将香港科技大学 HKUST VINS-Fusion（单目/双目 + IMU + 回环 + GPS 全局融合）迁移至 Ubuntu 20.04 + ROS2 Foxy 的移植工程，基于 `ament_cmake` 组织 `camera_models`（camodocal 相机模型）、`vins`（前端光流/特征跟踪与后端 Ceres 滑窗非线性优化）、`loop_fusion`（DBoW2 回环检测）与 `global_fusion`（结合 GeographicLib 融合 `/vins_estimator/odometry` 与 `/gps`）四个功能包。主节点入口 `vins/src/rosNodeTest.cpp` 使用 `rclcpp::executors::MultiThreadedExecutor` 与独立图像同步线程 `sync_process()`（双目 3ms 容差匹配）驱动 `Estimator`（`estimator.cpp`），支持 `ros2 run vins vins_node <config>` 与 `ros2 launch vins euroc.launch.py` 启动，并可按 `feature_tracker.h` 中的 `GPU_MODE` 宏切换 OpenCV CUDA 或纯 CPU 光流跟踪。项目沿用原版 VINS-Fusion 的 GPL-3.0 协议（各子包 `package.xml` 中 license 标签仍保留 `TODO` 占位）；本次核对仅基于静态源码与启动配置，未在 ROS2 环境中编译运行。
- [README.md](https://github.com/zinuok/VINS-Fusion-ROS2/blob/72023bc5d2abb14faa4c02a5c040d84f996b587a/README.md)
- [vins/src/rosNodeTest.cpp](https://github.com/zinuok/VINS-Fusion-ROS2/blob/72023bc5d2abb14faa4c02a5c040d84f996b587a/vins/src/rosNodeTest.cpp)
- [vins/launch/euroc.launch.py](https://github.com/zinuok/VINS-Fusion-ROS2/blob/72023bc5d2abb14faa4c02a5c040d84f996b587a/vins/launch/euroc.launch.py)
- [global_fusion/src/globalOptNode.cpp](https://github.com/zinuok/VINS-Fusion-ROS2/blob/72023bc5d2abb14faa4c02a5c040d84f996b587a/global_fusion/src/globalOptNode.cpp)
