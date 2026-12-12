# MuSHR

> 来源归档

- **标题：** MuSHR
- **类型：** repo
- **链接：** https://github.com/prl-mushr/mushr
- **Stars：** ~186（2026-05）
- **入库日期：** 2026-05-27
- **一句话说明：** 非完整约束小车竞速平台：ROS 导航教学、多车系统与低成本硬件。
- **沉淀到 wiki：** [navigation-slam-autonomy-stack](../../wiki/overview/navigation-slam-autonomy-stack.md)

---

## 核心定位

非完整约束小车竞速平台：ROS 导航教学、多车系统与低成本硬件。

本条目为 [导航·SLAM·自动驾驶栈 21 仓索引](navigation_slam_autonomy_stack_catalog.md) 组成部分。

---

## 对 wiki 的映射

- 总览：[navigation-slam-autonomy-stack](../../wiki/overview/navigation-slam-autonomy-stack.md)
- 选型：[lidar-slam-lio-vio-selection](../../wiki/comparisons/lidar-slam-lio-vio-selection.md)

## 固定版本一手资料复核

- **源码快照：** [2030b907](https://github.com/prl-mushr/mushr/tree/2030b907822ac333d00cc9674625198dde1886ed)。
- **通读：** 已完成
- **核对范围：** [README.md](https://github.com/prl-mushr/mushr/blob/2030b907822ac333d00cc9674625198dde1886ed/README.md)、[mushr_hardware/mushr_hardware/launch/racecar-uw-nano/sensors.launch](https://github.com/prl-mushr/mushr/blob/2030b907822ac333d00cc9674625198dde1886ed/mushr_hardware/mushr_hardware/launch/racecar-uw-nano/sensors.launch)，以覆盖本节点描述的功能边界为限；未构建、执行或连接设备。
- **许可核对：** 固定根树未发现单独 LICENSE 文件；注意各组件和硬件设计各有条款，公开并不等于整栈同一许可。
- **实现与复现边界：** 根 README 列出不同用途的 mushr_sim、mushr_mujoco_ros 和 mushr_rhc；本仓另有硬件传感器 launch。固定 sensors.launch 组合按延迟启动的 RealSense 与独立 YDLidar launch，不能视为同一时钟已对齐。
