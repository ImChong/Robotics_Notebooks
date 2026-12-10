# CHH3213/chhRobotics_CPP：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/CHH3213/chhRobotics_CPP
- **入库日期：** 2026-12-10
- **核对范围：** `README.md`、根目录 `CMakeLists.txt`、`PathPlanning/CMakeLists.txt`、`PathTracking/CMakeLists.txt` 以及 `PathPlanning/` 与 `PathTracking/` 下各算法示例 `main.cpp`（包括 A*、Dijkstra、APF、DWA、RRT/RRT*/RRT-Connect、Bezier、B-spline、五次多项式插值、Dubins、LQR 与 MPC）。
- **通读：** 已完成
- **核对的提交：** `c8bc45c5b3c5b8bbe5cee823681ab343c3a3f39f`
- **README：** https://github.com/CHH3213/chhRobotics_CPP/blob/c8bc45c5b3c5b8bbe5cee823681ab343c3a3f39f/README.md
- **维护方短描述：** 自动驾驶规划控制常用算法c++代码实现
- **核对结论：** 该仓库为自动驾驶与移动机器人常用规划、控制算法的 C++14 教学实现集合（对应作者 Python 仓库 `CHH3213/chhRobotics` 与 CSDN 博客专栏）。构建系统采用 CMake（最低版本 3.21），根 `CMakeLists.txt` 定义链接 `Python3::Python` 与 `Python3::NumPy` 的 `INTERFACE` 目标 `chhRobotics_CPP` 以支撑 `matplotlibcpp.h` 绘图，并挂载 `PathPlanning`（12 个规划可执行文件）与 `PathTracking`（7 个跟踪控制可执行文件）两个子工程。各算法均以独立 `main.cpp` 演示（离线二维算例 + 运动学小车仿真 + `matplotlibcpp` 实时绘图/存图），其中 `PathTracking/MPC` 依赖 `OsqpEigen`，`PathTracking/Model_Predictive_Speed_Steel_Control` 依赖 `ipopt`/CppAD。仓库根级未设置 `LICENSE` 文件，且 `PathTracking/CMakeLists.txt` 硬编码了 Python 3.10 头文件路径。
- [CMakeLists.txt](https://github.com/CHH3213/chhRobotics_CPP/blob/c8bc45c5b3c5b8bbe5cee823681ab343c3a3f39f/CMakeLists.txt)
- [PathPlanning/CMakeLists.txt](https://github.com/CHH3213/chhRobotics_CPP/blob/c8bc45c5b3c5b8bbe5cee823681ab343c3a3f39f/PathPlanning/CMakeLists.txt)
- [PathTracking/CMakeLists.txt](https://github.com/CHH3213/chhRobotics_CPP/blob/c8bc45c5b3c5b8bbe5cee823681ab343c3a3f39f/PathTracking/CMakeLists.txt)
- [PathTracking/LQR/main.cpp](https://github.com/CHH3213/chhRobotics_CPP/blob/c8bc45c5b3c5b8bbe5cee823681ab343c3a3f39f/PathTracking/LQR/main.cpp)
