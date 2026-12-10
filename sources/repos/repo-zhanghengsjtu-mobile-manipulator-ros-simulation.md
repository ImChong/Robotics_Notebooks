# zhanghengsjtu/mobile_manipulator_ros_simulation：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/zhanghengsjtu/mobile_manipulator_ros_simulation
- **入库日期：** 2026-12-10
- **核对范围：** 已通读该提交的 `README.md`、`src/gazebo不同控制接口对比.md`、`src/agv_stack/agv_control/src/agv_vel_controller.cpp`、`src/agv_stack/agv_navigation/launch/agv_navigation.launch`、`src/agv_stack/agv_navigation/launch/agv_navigation_impl.launch`、`src/agv_stack/map_builder/launch/mapping.launch`、`src/arm_stack/ur_description/launch/arm_gazebo.launch`、`src/mm_stack/mm_description/launch/mm_gazebo_control.launch`、`src/mm_stack/mm_description/urdf/mm.xacro`、`src/mm_stack/mm_moveit_config/launch/demo_gazebo.launch`、`src/mm_stack/mm_moveit_config/launch/gazebo.launch` 与 `src/mm_stack/mm_moveit_config/launch/move_group.launch`。
- **通读：** 已完成
- **核对的提交：** `2e13261a30928a26e725afe5f75265823379cf41`
- **README：** https://github.com/zhanghengsjtu/mobile_manipulator_ros_simulation/blob/2e13261a30928a26e725afe5f75265823379cf41/README.md
- **维护方短描述：** Mobile manipulator simulation. Including agv navigation + robotic arm moveit planning.
- **核对结论：** 该仓库是一个 ROS1 Catkin 工作空间，面向 Gazebo 仿真提供移动底盘（`agv_stack`）、UR5 机械臂（`arm_stack`）以及两者组合而成的移动操作复合机器人（`mm_stack`）的模型描述、建图导航与 MoveIt! 规划配置。核心工程设计在于将 AGV 底盘等效为 `x_joint`、`y_joint`、`angle_joint` 三个平面关节并采用 Gazebo 位置控制接口，再由 C++ 节点 `agv_vel_controller` 订阅 `/cmd_vel` 与 `/joint_states` 并积分发布至 `agv_joint_group_controller/command`，从而使全向等效底盘同时适配 `slam_gmapping`、`move_base`（`GlobalPlanner` + `TebLocalPlannerROS`）与 MoveIt! 联合仿真；此外 `mm.xacro` 通过固定关节 `ur5_2_agv` 将 UR5 挂载于 AGV 底座之上。仓库未见独立 `LICENSE` 文件。

## 核对的源码与文档入口

- [src/agv_stack/agv_control/src/agv_vel_controller.cpp](https://github.com/zhanghengsjtu/mobile_manipulator_ros_simulation/blob/2e13261a30928a26e725afe5f75265823379cf41/src/agv_stack/agv_control/src/agv_vel_controller.cpp)
- [src/agv_stack/agv_navigation/launch/agv_navigation_impl.launch](https://github.com/zhanghengsjtu/mobile_manipulator_ros_simulation/blob/2e13261a30928a26e725afe5f75265823379cf41/src/agv_stack/agv_navigation/launch/agv_navigation_impl.launch)
- [src/mm_stack/mm_description/urdf/mm.xacro](https://github.com/zhanghengsjtu/mobile_manipulator_ros_simulation/blob/2e13261a30928a26e725afe5f75265823379cf41/src/mm_stack/mm_description/urdf/mm.xacro)
- [src/mm_stack/mm_moveit_config/launch/demo_gazebo.launch](https://github.com/zhanghengsjtu/mobile_manipulator_ros_simulation/blob/2e13261a30928a26e725afe5f75265823379cf41/src/mm_stack/mm_moveit_config/launch/demo_gazebo.launch)
- [src/mm_stack/mm_moveit_config/launch/gazebo.launch](https://github.com/zhanghengsjtu/mobile_manipulator_ros_simulation/blob/2e13261a30928a26e725afe5f75265823379cf41/src/mm_stack/mm_moveit_config/launch/gazebo.launch)
