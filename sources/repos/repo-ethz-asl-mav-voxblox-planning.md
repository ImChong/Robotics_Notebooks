# ethz-asl/mav_voxblox_planning：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/ethz-asl/mav_voxblox_planning
- **入库日期：** 2026-12-10
- **核对范围：** 固定提交 `a90260baaa07cd046847d7a237ab17e2947dbce7` 下的 `README.md`、各子包 `package.xml`（`mav_voxblox_planning`、`mav_local_planner`、`loco_planner`、`voxblox_loco_planner`、`voxblox_rrt_planner`、`mav_path_smoothing`、`mav_planning_benchmark`、`mav_planning_rviz`）、`mav_local_planner/src/mav_local_planner_node.cpp`、`mav_local_planner/src/mav_local_planner.cpp` 与 `mav_local_planner/launch/firefly_mapping_planning.launch`。
- **通读：** 已完成
- **核对的提交：** `a90260baaa07cd046847d7a237ab17e2947dbce7`
- **README：** https://github.com/ethz-asl/mav_voxblox_planning/blob/a90260baaa07cd046847d7a237ab17e2947dbce7/README.md
- **维护方短描述：** MAV planning tools using voxblox as the map representation.
- **核对结论：** 该仓库为 ETH Zürich Autonomous Systems Lab 开源的微型飞行器（MAV）三维规划工具集（ROS1 Catkin metapackage，BSD 许可），以 Voxblox 增量式 TSDF/ESDF 体素地图为核心环境表示，提供基于 OMPL 的全局采样规划（`voxblox_rrt_planner`）、稀疏拓扑骨架规划（`voxblox_skeleton` / `voxblox_skeleton_planner`）、连续时间多项式避障轨迹优化（`loco_planner` / `voxblox_loco_planner`）及在线重规划执行节点 `mav_local_planner_node`。`MavLocalPlanner` 内嵌 `voxblox::EsdfServer` 与 `VoxbloxLocoPlanner`，订阅里程计与目标点并定期发布 `trajectory_msgs/MultiDOFJointTrajectory` 控制指令，配合 `mav_nonlinear_mpc` 或 RotorS 仿真闭环运行。仓库面向 Ubuntu 16.04+ 与 ROS Kinetic 及以上版本构建；本次核对为静态源码审查，未拉取 rosinstall 外部依赖或执行 Catkin 编译与 RotorS 仿真。
- [README.md](https://github.com/ethz-asl/mav_voxblox_planning/blob/a90260baaa07cd046847d7a237ab17e2947dbce7/README.md)
- [mav_local_planner/src/mav_local_planner_node.cpp](https://github.com/ethz-asl/mav_voxblox_planning/blob/a90260baaa07cd046847d7a237ab17e2947dbce7/mav_local_planner/src/mav_local_planner_node.cpp)
- [mav_local_planner/src/mav_local_planner.cpp](https://github.com/ethz-asl/mav_voxblox_planning/blob/a90260baaa07cd046847d7a237ab17e2947dbce7/mav_local_planner/src/mav_local_planner.cpp)
- [mav_local_planner/launch/firefly_mapping_planning.launch](https://github.com/ethz-asl/mav_voxblox_planning/blob/a90260baaa07cd046847d7a237ab17e2947dbce7/mav_local_planner/launch/firefly_mapping_planning.launch)
