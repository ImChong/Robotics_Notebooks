# anubhav1772/6-dof-robotic-arm：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/anubhav1772/6-dof-robotic-arm
- **入库日期：** 2026-12-10
- **核对范围：** 固定提交下的 `README.md`、`CMakeLists.txt`、5 个 ROS 功能包 `package.xml`、`owr_gazebo/launch/owr_spawn.launch`、`owr_moveit_config/launch/owr_simulation_execution.launch`、`owr_moveit_config/launch/demo_gazebo.launch`、`owr_manipulation/CMakeLists.txt` 及 `owr_moveit_config/CMakeLists.txt`。
- **通读：** 已完成
- **核对的提交：** `8d76e5ccaaa273f8cf89a71e06b8918b0e2b1f09`
- **README：** https://github.com/anubhav1772/6-dof-robotic-arm/blob/8d76e5ccaaa273f8cf89a71e06b8918b0e2b1f09/README.md
- **维护方短描述：** A 6-DoF robotic manipulation platform integrating ROS, Gazebo, MoveIt, IKFast, Robotiq gripper control, and perception-based planning using…
- **文档段落：** 入门指引、部署或推理说明
- **核对结论：** 该仓库是一个面向 ROS Noetic 与 Gazebo 11 的 6 自由度串联机械臂操作仿真工作空间，包含 `owr_description`、`owr_gazebo`、`owr_gripper_ikfast_arm_manipulator_plugin`、`owr_manipulation` 与 `owr_moveit_config` 五个 catkin 功能包。工作流通过 `owr_spawn.launch` 加载 URDF/Xacro 与 Gazebo 环境，再由 `owr_simulation_execution.launch` 启动 `robot_state_publisher`、Kinect TF、`move_group`、RViz 及外部依赖包 `robot_vision` 的点云预处理节点，结合 IKFast 解析逆解与 C++ 操作例程（如 `ArmMotion`、`PickNPlace`、`planning_scene_node`）执行轨迹规划与 OctoMap 避障。各功能包 `package.xml` 的 `<license>` 均仍标注 `TODO`，且本次仅完成静态源码与配置核对，未进行 catkin 编译或 Gazebo/MoveIt 仿真运行。
- [owr_gazebo/launch/owr_spawn.launch](https://github.com/anubhav1772/6-dof-robotic-arm/blob/8d76e5ccaaa273f8cf89a71e06b8918b0e2b1f09/owr_gazebo/launch/owr_spawn.launch)
- [owr_moveit_config/launch/owr_simulation_execution.launch](https://github.com/anubhav1772/6-dof-robotic-arm/blob/8d76e5ccaaa273f8cf89a71e06b8918b0e2b1f09/owr_moveit_config/launch/owr_simulation_execution.launch)
- [owr_manipulation/CMakeLists.txt](https://github.com/anubhav1772/6-dof-robotic-arm/blob/8d76e5ccaaa273f8cf89a71e06b8918b0e2b1f09/owr_manipulation/CMakeLists.txt)
- [owr_gripper_ikfast_arm_manipulator_plugin/package.xml](https://github.com/anubhav1772/6-dof-robotic-arm/blob/8d76e5ccaaa273f8cf89a71e06b8918b0e2b1f09/owr_gripper_ikfast_arm_manipulator_plugin/package.xml)
