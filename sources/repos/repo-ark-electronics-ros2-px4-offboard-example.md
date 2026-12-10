# ARK-Electronics/ROS2_PX4_Offboard_Example：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/ARK-Electronics/ROS2_PX4_Offboard_Example
- **入库日期：** 2026-12-10
- **核对范围：** `README.md`、`px4_offboard/package.xml`、`px4_offboard/setup.py`、`px4_offboard/launch/offboard_velocity_control.launch.py`、`px4_offboard/px4_offboard/control.py`、`processes.py`、`velocity_control.py` 与 `visualizer.py`（覆盖仓库全部 Python 源码与包配置）。
- **通读：** 已完成
- **核对的提交：** `65786c1b5386c2d20bc256f027b6991030cc610c`
- **README：** https://github.com/ARK-Electronics/ROS2_PX4_Offboard_Example/blob/65786c1b5386c2d20bc256f027b6991030cc610c/README.md
- **维护方短描述：** Example of controlling PX4 Velocity Setpoints with ROS2 Teleop controls
- **文档段落：** 入门指引
- **核对结论：** 该仓库提供一个基于 ROS 2 Humble 与 `px4_msgs`（Micro XRCE-DDS 桥接）的无人机 Offboard 速度遥控教学示例，衍生自 Jaeyoung Lim 的 `px4-offboard` 项目（README 首部同时提示教程后续已迁移至 C++ 版本 `ARK-Electronics/ros2_px4_teleop_example`）。`px4_offboard/launch/offboard_velocity_control.launch.py` 串联启动 4 个模块：`processes.py` 在独立终端调起 `MicroXRCEAgent` 与 PX4 Gazebo (`gz_x500`) 仿真，`control.py` 捕获键盘 WASD/方向键/空格并发布 `/offboard_velocity_cmd` 与 `/arm_message`，`velocity_control.py` 内置 `IDLE -> ARMING -> TAKEOFF -> LOITER -> OFFBOARD` 有限状态机并完成 FLU 到 NED 及世界航向角变换后输出 `TrajectorySetpoint`，`visualizer.py` 负责向 RViz2 发布位姿与轨迹。`package.xml` 声明 BSD-3 许可及 `px4_msgs`、`ros2launch` 依赖，而 `setup.py` 中列出的 `offboard_control` 入口点在当前仓库树中并无对应文件。
- [px4_offboard/package.xml](https://github.com/ARK-Electronics/ROS2_PX4_Offboard_Example/blob/65786c1b5386c2d20bc256f027b6991030cc610c/px4_offboard/package.xml)
- [px4_offboard/launch/offboard_velocity_control.launch.py](https://github.com/ARK-Electronics/ROS2_PX4_Offboard_Example/blob/65786c1b5386c2d20bc256f027b6991030cc610c/px4_offboard/launch/offboard_velocity_control.launch.py)
- [px4_offboard/px4_offboard/velocity_control.py](https://github.com/ARK-Electronics/ROS2_PX4_Offboard_Example/blob/65786c1b5386c2d20bc256f027b6991030cc610c/px4_offboard/px4_offboard/velocity_control.py)
- [px4_offboard/px4_offboard/control.py](https://github.com/ARK-Electronics/ROS2_PX4_Offboard_Example/blob/65786c1b5386c2d20bc256f027b6991030cc610c/px4_offboard/px4_offboard/control.py)
