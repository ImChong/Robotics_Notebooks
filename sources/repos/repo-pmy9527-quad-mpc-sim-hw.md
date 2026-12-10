# PMY9527/QUAD-MPC-SIM-HW：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/PMY9527/QUAD-MPC-SIM-HW
- **入库日期：** 2026-12-10
- **核对范围：** 固定提交 `943dc9ee8871fa540a81dfae2941abb518a70700` 下的 `README.md`、`CMakeLists.txt`、`package.xml`、`launch/gazeboSim.launch`、`src/main.cpp`、`src/FSM/FSM.cpp`、`src/FSM/State_MPC.cpp` 与 `src/control/Estimator.cpp`。
- **通读：** 已完成
- **核对的提交：** `943dc9ee8871fa540a81dfae2941abb518a70700`
- **README：** https://github.com/PMY9527/QUAD-MPC-SIM-HW/blob/943dc9ee8871fa540a81dfae2941abb518a70700/README.md
- **维护方短描述：** Inspired by the book, this is a basic implementation of a sim & real tested Model Predictive Controller for Unitree
- **文档段落：** 部署或推理说明
- **核对结论：** 该仓库是在宇树开源状态机框架 `unitree_guide`（包名仍为 `unitree_guide`）基础上扩展的四足机器人模型预测控制（MPC）ROS C++ 实现，使用 Quadprog++ 作为 QP 求解器并在 Unitree A1/Go1 Gazebo 仿真与 Go1 Air 实机上测试过（通过 `free_dog_sdk_cpp` 支持非教育版实机低层控制）。工程以 `CMakeLists.txt` 宏开关区分 `ROBOT_TYPE`（`A1`/`Go1`）、`PLATFORM`（`amd64`/`arm64`）以及 `SIMULATION`（`IOROS`）/ `REAL_ROBOT`（`IOFREE` 或 `IOSDK`），编译生成 `junior_ctrl` 节点。主程序在 `SCHED_FIFO` 实时调度下以 `dt = 0.002 s`（500 Hz）运行 `FSM::run()`，完成传感器收发、步态生成与卡尔曼状态估计（`Estimator`），并在切换到 `State_MPC`（按键盘 `'2'` 进入 `FixedStand` 后按 `'6'`）时基于单刚体模型构建 13 维状态 MPC 二次规划问题求解足端反力与关节力矩。仓库未附带独立 `LICENSE` 文件，`package.xml` 中 `<license>` 仍为 `TODO`。

## 已核对的关键文件

- [README.md](https://github.com/PMY9527/QUAD-MPC-SIM-HW/blob/943dc9ee8871fa540a81dfae2941abb518a70700/README.md)
- [CMakeLists.txt](https://github.com/PMY9527/QUAD-MPC-SIM-HW/blob/943dc9ee8871fa540a81dfae2941abb518a70700/CMakeLists.txt)
- [src/main.cpp](https://github.com/PMY9527/QUAD-MPC-SIM-HW/blob/943dc9ee8871fa540a81dfae2941abb518a70700/src/main.cpp)
- [src/FSM/FSM.cpp](https://github.com/PMY9527/QUAD-MPC-SIM-HW/blob/943dc9ee8871fa540a81dfae2941abb518a70700/src/FSM/FSM.cpp)
- [src/FSM/State_MPC.cpp](https://github.com/PMY9527/QUAD-MPC-SIM-HW/blob/943dc9ee8871fa540a81dfae2941abb518a70700/src/FSM/State_MPC.cpp)
