# anujjain-dev/unitree-go2-ros2：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/anujjain-dev/unitree-go2-ros2
- **入库日期：** 2026-12-10
- **核对范围：** 上游仓主页、`README.md`、`champ/` 各子包 `package.xml`、`champ_teleop/package.xml`、`champ/champ_bringup/launch/bringup.launch.py`、`champ/champ_base/src/quadruped_controller_node.cpp`、`champ/champ_base/src/state_estimation_node.cpp` 与 `robots/configs/go2_config/launch/gazebo.launch.py`（提交 `fdac259518`）。
- **通读：** 已完成
- **核对的提交：** `fdac259518930c8f03e79189c4d0fdd00fc47483`
- **README：** https://github.com/anujjain-dev/unitree-go2-ros2/blob/fdac259518930c8f03e79189c4d0fdd00fc47483/README.md
- **维护方短描述：** Developing robot description model for Unitree Go2 robot configured with Champ Legged Robots Research Repository
- **文档段落：** 入门指引
- **核对结论：** 该仓库将宇树 Unitree Go2 四足机器人的 URDF/Xacro 描述模型移植至 ROS 2 Humble，并与 CHAMP 四足控制框架集成以支持 Gazebo 仿真、RViz 可视化、键盘遥操及 2D/3D LiDAR（Hokuyo/Velodyne）挂载。仓库采用 `ament_cmake` 多包结构（`champ`、`champ_base`、`champ_bringup`、`champ_gazebo`、`go2_description`、`go2_config` 等），通过 `colcon build` 构建后由 `go2_config/launch/gazebo.launch.py` 串联 `champ_bringup` 与 `champ_gazebo`。在 `champ_base` 中，`quadruped_controller_node` 与 `state_estimation_node` 分别运行 `QuadrupedController` 与 `StateEstimation`，并配合 `robot_localization` 的两个 `ekf_node` 节点融合足式里程计与 IMU 输出。仓库根目录未提供顶层 `LICENSE`（GitHub API 许可字段为 `null`），各子包 `package.xml` 标明 BSD 或 Apache 2.0；README 明确标注 Gazebo SLAM 与 Nav2 集成尚处于未完成状态，且本次核对未执行 ROS 2 编译或 Gazebo 仿真。
- [champ/champ_bringup/launch/bringup.launch.py](https://github.com/anujjain-dev/unitree-go2-ros2/blob/fdac259518930c8f03e79189c4d0fdd00fc47483/champ/champ_bringup/launch/bringup.launch.py)
- [robots/configs/go2_config/launch/gazebo.launch.py](https://github.com/anujjain-dev/unitree-go2-ros2/blob/fdac259518930c8f03e79189c4d0fdd00fc47483/robots/configs/go2_config/launch/gazebo.launch.py)
- [champ/champ_base/src/quadruped_controller_node.cpp](https://github.com/anujjain-dev/unitree-go2-ros2/blob/fdac259518930c8f03e79189c4d0fdd00fc47483/champ/champ_base/src/quadruped_controller_node.cpp)
- [champ/champ_base/src/state_estimation_node.cpp](https://github.com/anujjain-dev/unitree-go2-ros2/blob/fdac259518930c8f03e79189c4d0fdd00fc47483/champ/champ_base/src/state_estimation_node.cpp)
