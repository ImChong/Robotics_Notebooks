# ZJU-FAST-Lab/EVA-planner：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/ZJU-FAST-Lab/EVA-planner
- **入库日期：** 2026-12-10
- **核对范围：** 固定提交 `48eac1e6d38c245fe17320de458d6a5920005771` 下的 `README.md`、`src/adaptive_planner/plan_manage/launch/simulation.launch`、`src/adaptive_planner/plan_manage/src/adaptive_planner_node.cpp`、`src/adaptive_planner/plan_manage/src/adaptive_replan_fsm.cpp` 与 `src/adaptive_planner/plan_manage/src/planner_manager.cpp`。
- **通读：** 已完成
- **核对的提交：** `48eac1e6d38c245fe17320de458d6a5920005771`
- **README：** https://github.com/ZJU-FAST-Lab/EVA-planner/blob/48eac1e6d38c245fe17320de458d6a5920005771/README.md
- **维护方短描述：** EVA-planner: an EnVironmental Adaptive Gradient-based Local Planner for Quadrotors.
- **核对结论：** `ZJU-FAST-Lab/EVA-planner` 是 ICRA 2021 论文 *EVA-Planner: Environmental Adaptive Quadrotor Planning* 的 ROS Catkin 开源实现（适配 Ubuntu 16.04/18.04/20.04，依赖 Armadillo 与 NLopt，仿真感知节点 `local_sensing` 默认关闭 `ENABLE_CUDA`）。核心规划栈位于 `src/adaptive_planner/`，包含 `plan_env`（`SDFMap` 与 `EDTEnvironment` 在线栅格/ESDF 建图）、`path_searching`（`Astar`、`low_mpc_optimizer` 与 `high_mpcc_optimizer` 多层规划器）、`plan_manage` 与 `traj_utils`。运行入口 `adaptive_planner_node` 启动 4 线程 `AsyncSpinner` 并初始化 `AdaptiveReplanFsm`：通过定时器调度低频全局/局部引导轨迹生成（`lowMpcCallback`，2 s）、基于环境自适应的局部 MPCC 高频重规划（`highMpccCallback`，周期 `Ts`）、安全碰撞检查（`trajSafetyCallback`，20 Hz）与 100 Hz 控制指令发布（`cmdCallback` 向 `/position_cmd` 输出 `quadrotor_msgs/PositionCommand`）。仓库未包含根目录 `LICENSE` 文件。

## 已核对的关键文件

- [README.md](https://github.com/ZJU-FAST-Lab/EVA-planner/blob/48eac1e6d38c245fe17320de458d6a5920005771/README.md)
- [src/adaptive_planner/plan_manage/launch/simulation.launch](https://github.com/ZJU-FAST-Lab/EVA-planner/blob/48eac1e6d38c245fe17320de458d6a5920005771/src/adaptive_planner/plan_manage/launch/simulation.launch)
- [src/adaptive_planner/plan_manage/src/adaptive_planner_node.cpp](https://github.com/ZJU-FAST-Lab/EVA-planner/blob/48eac1e6d38c245fe17320de458d6a5920005771/src/adaptive_planner/plan_manage/src/adaptive_planner_node.cpp)
- [src/adaptive_planner/plan_manage/src/adaptive_replan_fsm.cpp](https://github.com/ZJU-FAST-Lab/EVA-planner/blob/48eac1e6d38c245fe17320de458d6a5920005771/src/adaptive_planner/plan_manage/src/adaptive_replan_fsm.cpp)
- [src/adaptive_planner/plan_manage/src/planner_manager.cpp](https://github.com/ZJU-FAST-Lab/EVA-planner/blob/48eac1e6d38c245fe17320de458d6a5920005771/src/adaptive_planner/plan_manage/src/planner_manager.cpp)
