# Autoware

> 来源归档

- **标题：** Autoware
- **类型：** repo
- **链接：** https://github.com/autowarefoundation/autoware
- **Stars：** ~11650（2026-05）
- **入库日期：** 2026-05-27
- **一句话说明：** 开源自动驾驶全栈：感知、定位、规划、控制；ROS 2 与 Autoware Universe 模块化。
- **沉淀到 wiki：** [navigation-slam-autonomy-stack](../../wiki/overview/navigation-slam-autonomy-stack.md)、[autoware](../../wiki/entities/autoware.md)

---

## 核心定位

开源自动驾驶全栈：感知、定位、规划、控制；ROS 2 与 Autoware Universe 模块化。

本条目为 [导航·SLAM·自动驾驶栈 21 仓索引](navigation_slam_autonomy_stack_catalog.md) 组成部分。

---

## 对 wiki 的映射

- 总览：[navigation-slam-autonomy-stack](../../wiki/overview/navigation-slam-autonomy-stack.md)
- 选型：[lidar-slam-lio-vio-selection](../../wiki/comparisons/lidar-slam-lio-vio-selection.md)

## 固定版本一手资料复核

- **源码快照：** [796bc49b](https://github.com/autowarefoundation/autoware/tree/796bc49b886c792d133983d3f75baa8beae86721)。
- **通读：** 已完成
- **核对范围：** [README.md](https://github.com/autowarefoundation/autoware/blob/796bc49b886c792d133983d3f75baa8beae86721/README.md)、[LICENSE](https://github.com/autowarefoundation/autoware/blob/796bc49b886c792d133983d3f75baa8beae86721/LICENSE)、[src/README.md](https://github.com/autowarefoundation/autoware/blob/796bc49b886c792d133983d3f75baa8beae86721/src/README.md)、[repositories/autoware.repos](https://github.com/autowarefoundation/autoware/blob/796bc49b886c792d133983d3f75baa8beae86721/repositories/autoware.repos)，以覆盖本节点描述的功能边界为限；未构建、执行或连接设备。
- **许可核对：** 根 LICENSE 为 Apache-2.0；导入仓库、传感器驱动、地图和仿真资产的许可不随元仓统一。
- **实现与复现边界：** 固定主仓是多仓工作区的版本清单而非所有节点实现。repositories/autoware.repos 将 core、universe、launcher 分别钉到指定版本，其中 autoware_launch 是 0.53.1，旧文的 0.53.0 属原图快照，不是当前锁定版本。
