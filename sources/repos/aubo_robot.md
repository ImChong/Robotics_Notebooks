# aubo_robot

> 来源归档（国内具身开源全景）

- **标题：** aubo_robot
- **类型：** repo
- **机构：** 遨博智能
- **链接：** https://github.com/AuboRobot/aubo_robot
- **分类：** 工程与工具
- **入库日期：** 2026-09-06
- **一句话说明：** 遨博智能 开源项目 aubo_robot（工程与工具），见 [国内具身开源全景](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)。
- **沉淀到 wiki：** [`wiki/entities/cn-os-aubo-robot.md`](../../wiki/entities/cn-os-aubo-robot.md)

## 开源状态

- **固定提交的许可范围：** 根目录为三条款 BSD 文本，厂商库与第三方包另核对。

## 对 wiki 的映射

- [wiki/entities/cn-os-aubo-robot.md](../../wiki/entities/cn-os-aubo-robot.md)

## 一手资料核对

- **固定快照：** [`32210c0b`](https://github.com/AuboRobot/aubo_robot/tree/32210c0b465bc4eef4de01a0917a878c3b24e799)。
- **核对范围：** 仓库 README 及下列已核对文件，范围限本文所述入口、公开调用链和许可；较大实现文件仅核对相关接口和分支。未执行源码或连接硬件。
- **通读：** 已完成
- [`README.md`](https://github.com/AuboRobot/aubo_robot/blob/32210c0b465bc4eef4de01a0917a878c3b24e799/README.md)
- [`aubo_robot/aubo_i5_moveit_config/launch/moveit_planning_execution.launch`](https://github.com/AuboRobot/aubo_robot/blob/32210c0b465bc4eef4de01a0917a878c3b24e799/aubo_robot/aubo_i5_moveit_config/launch/moveit_planning_execution.launch)
- [`aubo_robot/aubo_driver/src/driver_node.cpp`](https://github.com/AuboRobot/aubo_robot/blob/32210c0b465bc4eef4de01a0917a878c3b24e799/aubo_robot/aubo_driver/src/driver_node.cpp)
- [`aubo_robot/aubo_controller/src/joint_trajectory_action.cpp`](https://github.com/AuboRobot/aubo_robot/blob/32210c0b465bc4eef4de01a0917a878c3b24e799/aubo_robot/aubo_controller/src/joint_trajectory_action.cpp)
- [`LICENSE`](https://github.com/AuboRobot/aubo_robot/blob/32210c0b465bc4eef4de01a0917a878c3b24e799/LICENSE)

- **源码要点：** i5 launch 虽声明 sim 却无条件启动模拟器与驱动；真实接口的条件分组被注释。JointTrajectoryAction 单独提供动作接口。
- **验证边界：** 本次仅静态核对 ROS 1 i5 路线，不推断 ROS 2 兼容性、厂商库内部或实机安全。
