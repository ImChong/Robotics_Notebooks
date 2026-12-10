# ZJU-FAST-Lab/ego-planner：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/ZJU-FAST-Lab/ego-planner
- **入库日期：** 2026-12-10
- **核对范围：** 上游仓库主页与 `bfda51284c8c1b476043255a8145ef925a3778a5` 提交下的 `README.md`、`src/planner/plan_manage/launch/simple_run.launch`、`src/planner/plan_manage/src/ego_planner_node.cpp`、`src/planner/plan_manage/src/ego_replan_fsm.cpp` 与 `src/planner/plan_manage/src/planner_manager.cpp`。
- **通读：** 已完成
- **核对的提交：** `bfda51284c8c1b476043255a8145ef925a3778a5`
- **README：** https://github.com/ZJU-FAST-Lab/ego-planner/blob/bfda51284c8c1b476043255a8145ef925a3778a5/README.md
- **文档段落：** Note (EGO-Swarm / ROS2)、Quick Start within 3 Minutes、Acknowledgements、EGO-Planner、Related Paper、Standard Compilation
- **核对结论：** 该仓库（GPL-3.0 许可）是浙江大学 FAST 实验室开源的无需构建 ESDF（欧氏有符号距离场）的四旋翼梯度局部轨迹规划器 EGO-Planner（RA-L 论文官方 ROS 1 `catkin` 实现），仓库同时内嵌 `uav_simulator`（`mockamap`、`local_sensing`、`odom_visualization`、`waypoint_generator` 与 `quadrotor_msgs`）。规划器核心由 `plan_env`（占有栅格地图 `GridMap`）、`path_searching`（`AStar`）、`bspline_opt`（基于单文件 `LBFGS-Lite` 的 `BsplineOptimizer`）与 `plan_manage`（`ego_planner_node`、`EGOReplanFSM`、`EGOPlannerManager` 与 `traj_server`）构成；README 提示更推荐使用后续演进仓库 `ZJU-FAST-Lab/ego-planner-swarm`（含 ROS 2 分支）。
- [README.md](https://github.com/ZJU-FAST-Lab/ego-planner/blob/bfda51284c8c1b476043255a8145ef925a3778a5/README.md)
- [src/planner/plan_manage/src/ego_planner_node.cpp](https://github.com/ZJU-FAST-Lab/ego-planner/blob/bfda51284c8c1b476043255a8145ef925a3778a5/src/planner/plan_manage/src/ego_planner_node.cpp)
- [src/planner/plan_manage/src/ego_replan_fsm.cpp](https://github.com/ZJU-FAST-Lab/ego-planner/blob/bfda51284c8c1b476043255a8145ef925a3778a5/src/planner/plan_manage/src/ego_replan_fsm.cpp)
- [src/planner/plan_manage/src/planner_manager.cpp](https://github.com/ZJU-FAST-Lab/ego-planner/blob/bfda51284c8c1b476043255a8145ef925a3778a5/src/planner/plan_manage/src/planner_manager.cpp)
