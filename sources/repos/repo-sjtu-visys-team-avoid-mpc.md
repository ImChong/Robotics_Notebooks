# SJTU-ViSYS-team/Avoid-MPC：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/SJTU-ViSYS-team/Avoid-MPC
- **入库日期：** 2026-12-10
- **核对范围：** 上游仓主页、`README.md`、`LICENSE`、`roswrapper/ros/src/avoid_mpc/CMakeLists.txt`、`roswrapper/ros/src/avoid_mpc/launch/mpc_obstacle_avoidance_sim.launch`、`roswrapper/ros/src/avoid_mpc/src/mpc_obstacle_avoidance_node.cpp`、`roswrapper/ros/src/avoid_mpc/src/AvoidanceStateMachine.cpp`、`roswrapper/ros/src/avoid_mpc/src/HighLvlMpc.cpp`、`roswrapper/ros/src/avoid_mpc/tools/mpc_obstacle_casadi.py` 与 `roswrapper/MavLinkCom/README.md`（提交 `04717780ba`）。
- **通读：** 已完成
- **核对的提交：** `04717780ba6f2a0d5f4daaec4d75290e29d627a8`
- **README：** https://github.com/SJTU-ViSYS-team/Avoid-MPC/blob/04717780ba6f2a0d5f4daaec4d75290e29d627a8/README.md
- **维护方短描述：** Mapless Collision-Free Flight via MPC using Dual KD-Trees in Cluttered Environments(IROS 2025)
- **文档段落：** 入门指引、引用信息
- **核对结论：** Avoid-MPC（IROS 2025）是上海交通大学 ViSYS 团队开源的无地图四旋翼避障飞行框架，直接以深度相机点云与稀疏航点作为输入，利用双 KD 树（Obstacle KD-Tree 提供实时避障最近点、Edge KD-Tree 提供初始轨迹猜测以逃离局部极小值）驱动非线性模型预测控制（MPC）生成控制指令。工程以 Ubuntu 20.04 + ROS1 Noetic 为目标环境，依赖源码编译的 CasADi 3.6.4（开启 IPOPT 与 MUMPS）、Eigen3、OpenCV 4 与 PCL；用户需先运行 `tools/mpc_obstacle_casadi.py` 通过 `mpc.GenerateC()` 生成并编译共享库 `mpc_obstacle_v2.so`，再构建 `roswrapper/ros` 并由 `mpc_obstacle_avoidance_sim.launch` 联动独立 AirSim 仿真器、`bfctrl_node` 与 C++ 节点 `mpc_obstacle_avoidance_node`（内部由 `AvoidanceStateMachine` 调用 `ObstacleAvoidanceMPC` 求解 10 维状态 / 4 维控制输入 NLP）。项目采用 MIT 协议开源；本次核对仅基于静态源码与 launch 文件，未下载 AirSim 场景包或编译运行仿真飞行。
- [README.md](https://github.com/SJTU-ViSYS-team/Avoid-MPC/blob/04717780ba6f2a0d5f4daaec4d75290e29d627a8/README.md)
- [roswrapper/ros/src/avoid_mpc/launch/mpc_obstacle_avoidance_sim.launch](https://github.com/SJTU-ViSYS-team/Avoid-MPC/blob/04717780ba6f2a0d5f4daaec4d75290e29d627a8/roswrapper/ros/src/avoid_mpc/launch/mpc_obstacle_avoidance_sim.launch)
- [roswrapper/ros/src/avoid_mpc/src/AvoidanceStateMachine.cpp](https://github.com/SJTU-ViSYS-team/Avoid-MPC/blob/04717780ba6f2a0d5f4daaec4d75290e29d627a8/roswrapper/ros/src/avoid_mpc/src/AvoidanceStateMachine.cpp)
- [roswrapper/ros/src/avoid_mpc/tools/mpc_obstacle_casadi.py](https://github.com/SJTU-ViSYS-team/Avoid-MPC/blob/04717780ba6f2a0d5f4daaec4d75290e29d627a8/roswrapper/ros/src/avoid_mpc/tools/mpc_obstacle_casadi.py)
