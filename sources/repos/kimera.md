# Kimera

> 来源归档

- **标题：** Kimera
- **类型：** repo
- **链接：** https://github.com/MIT-SPARK/Kimera
- **Stars：** ~2077（2026-05）
- **入库日期：** 2026-05-27
- **一句话说明：** MIT SPARK 语义 SLAM 套件索引：Kimera-VIO、RPGO、Semantics 模块化组合。
- **沉淀到 wiki：** [lidar-slam-lio-vio-selection](../../wiki/comparisons/lidar-slam-lio-vio-selection.md)

---

## 核心定位

MIT SPARK 语义 SLAM 套件索引：Kimera-VIO、RPGO、Semantics 模块化组合。

本条目为 [导航·SLAM·自动驾驶栈 21 仓索引](navigation_slam_autonomy_stack_catalog.md) 组成部分。

---

## 对 wiki 的映射

- 总览：[navigation-slam-autonomy-stack](../../wiki/overview/navigation-slam-autonomy-stack.md)
- 选型：[lidar-slam-lio-vio-selection](../../wiki/comparisons/lidar-slam-lio-vio-selection.md)

## 固定版本一手资料复核

- **源码快照：** [fc337606](https://github.com/MIT-SPARK/Kimera/tree/fc33760636068ea0b2dca5e9d7958ee9a03888b1)。
- **通读：** 已完成
- **核对范围：** [README.md](https://github.com/MIT-SPARK/Kimera/blob/fc33760636068ea0b2dca5e9d7958ee9a03888b1/README.md)、[LICENSE.BSD](https://github.com/MIT-SPARK/Kimera/blob/fc33760636068ea0b2dca5e9d7958ee9a03888b1/LICENSE.BSD)，以覆盖本节点描述的功能边界为限；未构建、执行或连接设备。
- **许可核对：** 固定索引仓 LICENSE.BSD 为 BSD-2-Clause；子仓各自核对。
- **实现与复现边界：** 索引列出四个模块但实际分布在三个代码仓：VIO 和 Mesher 同在 Kimera-VIO，RPGO 和 Semantics 各自独立。组装环境、对齐相机/IMU 并确认回环后端后才有可复现的 SLAM 栈。该索引没有单仓运行入口。
