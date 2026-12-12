# Panthera-HT_ROS2

> 来源归档（国内具身开源全景）

- **标题：** Panthera-HT_ROS2
- **类型：** repo
- **机构：** 高擎机电
- **链接：** https://github.com/HighTorque-Robotics/Panthera-HT_ROS2
- **分类：** SDK/驱动
- **入库日期：** 2026-09-06
- **一句话说明：** 高擎机电 开源项目 Panthera-HT_ROS2（SDK/驱动），见 [国内具身开源全景](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)。
- **沉淀到 wiki：** [`wiki/entities/cn-os-panthera-ht-ros2.md`](../../wiki/entities/cn-os-panthera-ht-ros2.md)

## 开源状态

- **固定提交的许可范围：** 根目录 MIT；内置 SDK、LCM、校准组件各按文件核对。

## 对 wiki 的映射

- [wiki/entities/cn-os-panthera-ht-ros2.md](../../wiki/entities/cn-os-panthera-ht-ros2.md)

## 一手资料核对

- **固定快照：** [`afcdc214`](https://github.com/HighTorque-Robotics/Panthera-HT_ROS2/tree/afcdc2148ca36f44e94e870dc8ad351c5e217360)。
- **核对范围：** 仓库 README 及下列已核对文件，范围限本文所述入口、公开调用链和许可；较大实现文件仅核对相关接口和分支。未执行源码或连接硬件。
- **通读：** 已完成
- [`README.md`](https://github.com/HighTorque-Robotics/Panthera-HT_ROS2/blob/afcdc2148ca36f44e94e870dc8ad351c5e217360/README.md)
- [`src/panthera_bringup/launch/hardware_moveit_rviz.launch.py`](https://github.com/HighTorque-Robotics/Panthera-HT_ROS2/blob/afcdc2148ca36f44e94e870dc8ad351c5e217360/src/panthera_bringup/launch/hardware_moveit_rviz.launch.py)
- [`src/panthera_bringup/config/ros2_controllers.yaml`](https://github.com/HighTorque-Robotics/Panthera-HT_ROS2/blob/afcdc2148ca36f44e94e870dc8ad351c5e217360/src/panthera_bringup/config/ros2_controllers.yaml)
- [`src/panthera_hardware/src/panthera_hardware_interface.cpp`](https://github.com/HighTorque-Robotics/Panthera-HT_ROS2/blob/afcdc2148ca36f44e94e870dc8ad351c5e217360/src/panthera_hardware/src/panthera_hardware_interface.cpp)
- [`LICENSE`](https://github.com/HighTorque-Robotics/Panthera-HT_ROS2/blob/afcdc2148ca36f44e94e870dc8ad351c5e217360/LICENSE)

- **源码要点：** 示例启动透过机器人描述与控制器配置拉起硬件控制；JointTrajectoryController 的关节指令通过硬件系统插件读写。
- **验证边界：** 项目根许可不代替内置 LCM 与校准等子项目许可；不以静态调用顺序判断闭环实时性。
