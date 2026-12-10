# rongbohou/px4_fast_planner：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/rongbohou/px4_fast_planner
- **入库日期：** 2026-12-10
- **核对范围：** 上游仓主页、`README.md`、`LICENSE`、`CMakeLists.txt`、`package.xml`、`run_ego_planner_sim.sh`、`run_ego_planner_data_player.sh`、`launch/px4_ego_planner.launch`、`launch/px4_ego_planner_core.launch`、`launch/ego_algorithm.xml`、`launch/mavros.launch`、`scripts/offboard_node.py`、`scripts/camera_pose_publisher.py` 与 `scripts/trajectory_msg_converter.py`（提交 `32c9e0870a`）。
- **通读：** 已完成
- **核对的提交：** `32c9e0870a3cb30c1bd724e5507c312782ee88ee`
- **README：** https://github.com/rongbohou/px4_fast_planner/blob/32c9e0870a3cb30c1bd724e5507c312782ee88ee/README.md
- **核对结论：** 该仓库为基于 Ubuntu 20.04 + ROS1 Noetic 将浙大 `ego-planner-swarm` 局部轨迹规划器与 PX4 飞控 / MAVROS / Gazebo 仿真集成的胶水配置与桥接脚本包（衍生自 Mohamed Abdelkader 的 MIT 开源工程）。仓库自身不包含规划器 C++ 核心源码（`CMakeLists.txt` 中无编译目标，仅由 `install/setup.sh` 外部拉取依赖），核心内容由 Gazebo 无人机深度相机模型（`iris_depth_camera`、`outdoor_village.world`）、MAVROS/PX4 SITL 与 `ego_planner` 启动文件以及三个 Python 桥接节点构成：`camera_pose_publisher.py` 将 `world -> camera_link` TF 变换以 30Hz 发布为 `camera/pose`；`offboard_node.py` 自动解锁无人机并切换至 PX4 `OFFBOARD` 模式悬停在 `(0, 0, 2)`；`trajectory_msg_converter.py` 将 `ego_planner/traj_server` 输出的 `quadrotor_msgs/PositionCommand`（`/planning/ref_traj`）转换为控制所需的 `MultiDOFJointTrajectory` 与 `/mavros/setpoint_raw/local`（`mavros_msgs/PositionTarget`）。仓库根目录 `LICENSE` 为 MIT 协议（`package.xml` 中 license 标签仍保留 `TODO`）。本次核对仅基于静态源码与 launch 配置，未搭建 PX4 SITL 或运行仿真飞行。
- [README.md](https://github.com/rongbohou/px4_fast_planner/blob/32c9e0870a3cb30c1bd724e5507c312782ee88ee/README.md)
- [launch/px4_ego_planner.launch](https://github.com/rongbohou/px4_fast_planner/blob/32c9e0870a3cb30c1bd724e5507c312782ee88ee/launch/px4_ego_planner.launch)
- [scripts/trajectory_msg_converter.py](https://github.com/rongbohou/px4_fast_planner/blob/32c9e0870a3cb30c1bd724e5507c312782ee88ee/scripts/trajectory_msg_converter.py)
- [scripts/offboard_node.py](https://github.com/rongbohou/px4_fast_planner/blob/32c9e0870a3cb30c1bd724e5507c312782ee88ee/scripts/offboard_node.py)
