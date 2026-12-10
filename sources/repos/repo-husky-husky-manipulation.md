# husky/husky_manipulation：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/husky/husky_manipulation
- **入库日期：** 2026-12-10
- **核对范围：** 固定提交 `1f92531d9cf5e4337564c14537e5fc4a325d7c36` 下的 `docs/README.md`、元包 `husky_manipulation/package.xml`、各机械臂集成子包 `package.xml`（`husky_ur_*`、`husky_dual_ur_*`、`husky_franka_*`、`husky_gen3_*`、`husky_dual_gen3_*`、`husky_kinova_*`）及 `husky_dual_ur_moveit_config/launch/husky_dual_ur_moveit_planning_execution.launch`。
- **通读：** 已完成
- **核对的提交：** `1f92531d9cf5e4337564c14537e5fc4a325d7c36`
- **维护方短描述：** Repository to store all necessary packages for common manipulator integrations
- **核对结论：** 该仓库为 Clearpath Husky 移动底盘搭载常见工业/协作机械臂的官方 ROS1（默认分支 `noetic-devel`）移动操作集成包集合，采用 BSD 许可（各 `package.xml` 声明）。仓库按机械臂类型拆分为 `description`（通过 `URDF_EXTRA` 挂载 xacro 描述）、`bringup`（底层硬件驱动启动，如 `ur_modern_driver`、`franka_control`、`kortex_driver`）和 `moveit_config`（自动生成的 MoveIt 配置与 `move_group` 规划执行 launch），覆盖单/双 UR、UR+Robotiq 2F-85 夹爪、Franka Emika 与单/双 Kinova Gen3 构型。UR 与 Kinova 驱动/描述依赖需通过随仓 `.rosinstall` 配合 `wstool` 源码拉取，Franka 依赖 `rosdep install franka_ros`；本次核对仅静态审阅文档与 ROS 配置，未在 ROS Noetic 环境下编译或运行仿真/真机。
- [docs/README.md](https://github.com/husky/husky_manipulation/blob/1f92531d9cf5e4337564c14537e5fc4a325d7c36/docs/README.md)
- [husky_manipulation/package.xml](https://github.com/husky/husky_manipulation/blob/1f92531d9cf5e4337564c14537e5fc4a325d7c36/husky_manipulation/package.xml)
- [husky_franka_bringup/package.xml](https://github.com/husky/husky_manipulation/blob/1f92531d9cf5e4337564c14537e5fc4a325d7c36/husky_franka_bringup/package.xml)
- [husky_dual_ur_moveit_config/launch/husky_dual_ur_moveit_planning_execution.launch](https://github.com/husky/husky_manipulation/blob/1f92531d9cf5e4337564c14537e5fc4a325d7c36/husky_dual_ur_moveit_config/launch/husky_dual_ur_moveit_planning_execution.launch)
