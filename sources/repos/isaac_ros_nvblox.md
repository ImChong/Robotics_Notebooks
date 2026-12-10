# Isaac ROS Nvblox

> 来源归档

- **标题：** Isaac ROS Nvblox
- **类型：** repo
- **链接：** https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_nvblox
- **Stars：** ~703（2026-05）
- **入库日期：** 2026-05-27
- **核对范围：** `NVIDIA-ISAAC-ROS/isaac_ros_nvblox@79654d2` 的 `nvblox_examples_bringup/launch/{realsense_example,perception/nvblox}.launch.py`、`nvblox_ros/src/nvblox_node_main.cpp`、`nvblox_ros/src/lib/{nvblox_node,transformer}.cpp`（构造、订阅/发布、tick 与 ESDF 导出相关段；`nvblox_core` 子模块未读）
- **通读：** 已完成
- **一句话说明：** GPU TSDF/ESDF 重建，为 Nav2 提供 3D 代价地图与动态障碍处理。
- **沉淀到 wiki：** [isaac-ros-nvblox](../../wiki/entities/isaac-ros-nvblox.md)、[navigation-slam-autonomy-stack](../../wiki/overview/navigation-slam-autonomy-stack.md)

---

## 核心定位

GPU TSDF/ESDF 重建，为 Nav2 提供 3D 代价地图与动态障碍处理。

本条目为 [导航·SLAM·自动驾驶栈 21 仓索引](navigation_slam_autonomy_stack_catalog.md) 组成部分。

---

## 对 wiki 的映射

- 总览：[navigation-slam-autonomy-stack](../../wiki/overview/navigation-slam-autonomy-stack.md)
- 选型：[lidar-slam-lio-vio-selection](../../wiki/comparisons/lidar-slam-lio-vio-selection.md)
