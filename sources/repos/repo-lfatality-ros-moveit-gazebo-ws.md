# lFatality/ros_moveit_gazebo_ws：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/lFatality/ros_moveit_gazebo_ws
- **入库日期：** 2026-12-10
- **核对范围：** 固定提交 `3c44b285e46d93caccf813d8728e97b21a2883a3` 下的 `README.md`、`LICENSE.md`、`src/arm_description/package.xml`、`src/arm_moveit_config/package.xml`、`src/arm_moveit_config/launch/demo.launch`、`src/arm_moveit_config/launch/demo_gazebo.launch`、`src/arm_moveit_config/launch/gazebo.launch` 与 `src/arm_moveit_config/launch/run_benchmark_ompl.launch`。
- **通读：** 已完成
- **核对的提交：** `3c44b285e46d93caccf813d8728e97b21a2883a3`
- **README：** https://github.com/lFatality/ros_moveit_gazebo_ws/blob/3c44b285e46d93caccf813d8728e97b21a2883a3/README.md
- **维护方短描述：** A repo with an example how to use a manipulator URDF with moveIt and Gazebo
- **核对结论：** 该仓库是一个面向 ROS1（Catkin）初学者的机械臂 URDF + MoveIt + Gazebo 联动教学示例工作空间，根目录采用 MIT 许可（`arm_moveit_config/package.xml` 由 MoveIt Setup Assistant 生成，标注 BSD）。工作空间仅包含 `arm_description`（定义机械臂 URDF 与 `arm_urdf.urdf`）和 `arm_moveit_config`（包含 SRDF、OMPL/CHOMP 规划配置、`ros_controllers.yaml` 及 `demo.launch`、`gazebo.launch`、`move_group.launch`、`moveit_rviz.launch`、`demo_gazebo.launch`、`run_benchmark_ompl.launch` 等 launch 文件）。README 详细拆解了从纯 URDF 出发经 MoveIt Setup Assistant 生成控制器、补充 `joint_state_controller` 与 `robot_state_publisher` 并在 Gazebo 中加载执行的步骤；本次核对仅为静态检查，未启动 ROS1、Gazebo 或 MoveIt 运行验证。
- [README.md](https://github.com/lFatality/ros_moveit_gazebo_ws/blob/3c44b285e46d93caccf813d8728e97b21a2883a3/README.md)
- [src/arm_moveit_config/launch/demo.launch](https://github.com/lFatality/ros_moveit_gazebo_ws/blob/3c44b285e46d93caccf813d8728e97b21a2883a3/src/arm_moveit_config/launch/demo.launch)
- [src/arm_moveit_config/launch/demo_gazebo.launch](https://github.com/lFatality/ros_moveit_gazebo_ws/blob/3c44b285e46d93caccf813d8728e97b21a2883a3/src/arm_moveit_config/launch/demo_gazebo.launch)
- [src/arm_moveit_config/launch/gazebo.launch](https://github.com/lFatality/ros_moveit_gazebo_ws/blob/3c44b285e46d93caccf813d8728e97b21a2883a3/src/arm_moveit_config/launch/gazebo.launch)
