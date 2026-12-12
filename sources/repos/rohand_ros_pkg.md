# rohand_ros_pkg

> 来源归档（国内具身开源全景）

- **标题：** rohand_ros_pkg
- **类型：** repo
- **机构：** 傲意科技
- **链接：** https://github.com/oymotion/rohand_ros_pkg
- **分类：** SDK/驱动
- **入库日期：** 2026-09-06
- **一句话说明：** 傲意科技 开源项目 rohand_ros_pkg（SDK/驱动），见 [国内具身开源全景](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)。
- **沉淀到 wiki：** [`wiki/entities/cn-os-rohand-ros-pkg.md`](../../wiki/entities/cn-os-rohand-ros-pkg.md)

## 开源状态

- **许可：** 根目录 MIT；硬件、固件与依赖条款另查。

## 对 wiki 的映射

- [wiki/entities/cn-os-rohand-ros-pkg.md](../../wiki/entities/cn-os-rohand-ros-pkg.md)

## 一手资料核对

- **固定源码：** [`2f7dd356`](https://github.com/oymotion/rohand_ros_pkg/tree/2f7dd3566af90804c880663517c0726ca0dae81a)
- **核对范围：** 读取下列固定版本的公开资料；通读状态限本文所述文档与接口，不覆盖固件、SDK 二进制内部或整机联调。未运行上游项目。
- **通读：** 已完成

- [README.md](https://github.com/oymotion/rohand_ros_pkg/blob/2f7dd3566af90804c880663517c0726ca0dae81a/README.md)
- [package.xml](https://github.com/oymotion/rohand_ros_pkg/blob/2f7dd3566af90804c880663517c0726ca0dae81a/package.xml)
- [scripts/roh_lites001_node/rohand_modbus_lites001.py](https://github.com/oymotion/rohand_ros_pkg/blob/2f7dd3566af90804c880663517c0726ca0dae81a/scripts/roh_lites001_node/rohand_modbus_lites001.py)
- [LICENSE](https://github.com/oymotion/rohand_ros_pkg/blob/2f7dd3566af90804c880663517c0726ca0dae81a/LICENSE)

**实现证据：** Lite S001 的 Modbus 节点独立处理关节目标回调与后台轮询，后者读寄存器并发布 joint state；该函数的力寄存器示例被注释，不应宣称同时输出力反馈。

**许可：** 根目录 MIT；硬件、固件与依赖条款另查。

**复现边界：** README 混有 ROS 1 命令及特定 ROS 2 示例；此处所核对的 Modbus 脚本用 rospy，不从一个节点外推所有 ROS 版本与型号。
