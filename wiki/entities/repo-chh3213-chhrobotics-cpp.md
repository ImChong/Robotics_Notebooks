---
type: entity
status: complete
project_id: repo-chh3213-chhrobotics-cpp
updated: '2026-12-10'
tags:
- repo
- github
summary: CHH3213/chhRobotics_CPP 的独立仓库级详情；自动驾驶与移动机器人路径规划（A*/RRT/DWA/曲线）与轨迹跟踪控制（PID/Pure Pursuit/Stanley/LQR/MPC）C++14 算法实现集合。
code: https://github.com/CHH3213/chhRobotics_CPP
repository_owner: CHH3213
original:
- ../../sources/repos/repo-chh3213-chhrobotics-cpp.md
sources:
- ../../sources/repos/repo-chh3213-chhrobotics-cpp.md
related:
- ../methods/ai-benchmark-evaluation.md
- ../methods/engineering-simulation-workflow.md
---

# chhRobotics_CPP 仓库详情 | CHH3213/chhRobotics_CPP

## 一句话定义

`CHH3213/chhRobotics_CPP` 是一个面向自动驾驶规划与控制学习的 C++14 算法代码库，将路径规划与轨迹跟踪两大模块拆分为 19 个可独立编译运行的可视化示例程序。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| RRT | Rapidly-exploring Random Tree | 快速扩展随机树，仓库包含基础 RRT、RRT-Connect 与 RRT* 三种变体 |
| DWA | Dynamic Window Approach | 动态窗口法，基于速度采样与评价函数的局部避障规划示例 |
| LQR | Linear Quadratic Regulator | 线性二次型调节器，通过误差状态空间矩阵求解前轮转角控制量 |
| MPC | Model Predictive Control | 模型预测控制，分别基于 `OsqpEigen` 与 `CppAD/Ipopt` 实现轨迹跟踪 |

## 为什么重要

许多教材或论文中的规划控制算法只提供伪代码或 MATLAB/Python 脚本，工程入门者迁移到 C++ 与 Eigen 时往往缺少直观对照。该仓库以简洁的面向对象 C++ 类和统一的二维运动学/参考轨迹工具（`KinematicModel`、`MyReferencePath`）组织经典算法，配合作者对应的 Python 仓库与推导博客，适合作为规划与控制基础模块的阅读和练手基线。

## 核心机制与资料入口

项目通过根 `CMakeLists.txt` 构建统一接口库 `chhRobotics_CPP`（链接 Eigen3 与嵌入式 Python3/NumPy 供 `matplotlibcpp.h` 调用 Matplotlib 绘图），并挂载两个核心子目录：

1. **路径规划子模块（`PathPlanning/`，12 个演示目标）**：
   - 图搜索与栅格规划：`dijkstra_demo`（Dijkstra）、`astar_demo`（A*）；
   - 采样规划：`rrt_demo`（RRT）、`rrt_connect_demo`（RRT-Connect）、`rrt_star_demo`（RRT*）；
   - 局部避障与曲线生成：`apf_demo`（人工势场法）、`dwa_demo`（DWA）、`bezier_demo`（贝塞尔曲线）、`b_spline_demo`（均匀/准均匀/分段 B 样条）、`curve_demo`（五次多项式换道插值）、`dubins_demo`（Dubins 曲线）与 `rs_demo`（Reeds-Shepp 曲线）。
2. **轨迹跟踪子模块（`PathTracking/`，7 个演示目标）**：共用 `utils/KinematicModel` 与 `utils/MyReferencePath` 仿真闭环，实现 `pid_demo`、`pure_pursuit_demo`、`stanley_demo`、`rear_wheel_feedback_demo`、`lqr_demo`、`mpc_demo`（链接 `OsqpEigen::OsqpEigen`）以及 `mpc_speed_steel_demo`（链接 `ipopt`）。

### 构建与模块结构

```mermaid
flowchart TB
    Root["根 CMakeLists.txt (C++14, Eigen3, Python3/NumPy)"] --> Lib["INTERFACE 库 chhRobotics_CPP"]
    Root --> PP["PathPlanning/ (12 个独立 *_demo 目标)"]
    Root --> PT["PathTracking/ (7 个独立 *_demo 目标)"]
    PP --> PP1["搜索/采样 (A*, Dijkstra, RRT 系列)"]
    PP --> PP2["局部/曲线 (DWA, APF, B-spline, Dubins, RS)"]
    PT --> PT1["几何/PID 跟踪 (PID, PurePursuit, Stanley, 后轮反馈)"]
    PT --> PT2["优化控制 (LQR, MPC-OsqpEigen, MPC-Ipopt)"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant Main as "各算法 main.cpp (以 LQR / A* 为例)"
    participant Ref as "MyReferencePath / 栅格障碍图"
    participant Algo as "LQRControl / MPCControl / Astar"
    participant Plant as "KinematicModel (ugv)"
    participant Plot as "matplotlibcpp (plt)"
    Main->>Ref: 构造参考轨迹或障碍物坐标集合
    Main->>Algo: 初始化控制器或规划器参数
    alt 路径规划示例 (如 Astar)
        Main->>Algo: "planning(start, goal) 生成二维路径点"
        Algo-->>Main: 返回路径坐标序列
    else 闭环跟踪示例 (如 LQR / MPC)
        loop 仿真步进迭代
            Main->>Ref: "calcTrackError() / calc_ref_trajectory()"
            Main->>Algo: "lqrControl() / linearMPCControl() 计算控制量"
            Main->>Plant: "updateState(a, delta) 更新车辆状态"
            Main->>Plot: 实时刷新参考线与实际轨迹
        end
    end
    Main->>Plot: "plt::save() 导出 PNG 并 plt::show() 展示"
```

> 图依据：本时序图依据 `PathPlanning/A_Star/main.cpp`、`PathTracking/LQR/main.cpp` 与 `PathTracking/MPC/main.cpp` 的实际对象调用流程绘制。

## 工程实践

- **编译与环境依赖**：作者在 Ubuntu 20.04 下通过 CMake（`>=3.21`）+ CLion 构建；编译前需安装 `libeigen3-dev`、Python3 `matplotlib`（供 `matplotlibcpp.h` 嵌入调用），若启用两个 MPC 目标还需安装 `OsqpEigen` 以及 `CppAD` + `Ipopt`。
- **已知路径硬编码与构建注意点**：`PathTracking/CMakeLists.txt` 中硬编码了 `/usr/include/python3.10` 与 `/usr/local/lib/python3.10/dist-packages/numpy/core/include`，非 Python 3.10 环境需按本机路径调整；`PathTracking/CMakeLists.txt` 中关于 `mpc_demo` 仍留有 `osqp待实现` 注释，而 `B-spline/main.cpp` 在运行时需通过标准输入 `cin` 交互选择样条类型。

## 局限

本页基于提交 `c8bc45c5b3c5` 的源码与 CMake 配置静态核对，未在本机配置 Eigen3/OsqpEigen/Ipopt 环境并实际编译或运行各个 `*_demo` 可执行文件。仓库根目录未声明开源许可证（`license: None`），且实现面向教学演示而非车规级实车部署。

## 关联页面

- [ai-benchmark-evaluation](../methods/ai-benchmark-evaluation.md)
- [engineering-simulation-workflow](../methods/engineering-simulation-workflow.md)

## 参考来源

- [上游 GitHub](https://github.com/CHH3213/chhRobotics_CPP)
- [核对的 README](https://github.com/CHH3213/chhRobotics_CPP/blob/c8bc45c5b3c5b8bbe5cee823681ab343c3a3f39f/README.md)
- [根 CMake 构建文件](https://github.com/CHH3213/chhRobotics_CPP/blob/c8bc45c5b3c5b8bbe5cee823681ab343c3a3f39f/CMakeLists.txt)
- [路径规划 CMake 配置](https://github.com/CHH3213/chhRobotics_CPP/blob/c8bc45c5b3c5b8bbe5cee823681ab343c3a3f39f/PathPlanning/CMakeLists.txt)
- [路径跟踪 CMake 配置](https://github.com/CHH3213/chhRobotics_CPP/blob/c8bc45c5b3c5b8bbe5cee823681ab343c3a3f39f/PathTracking/CMakeLists.txt)
- [档案与版本信息](../../sources/repos/repo-chh3213-chhrobotics-cpp.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
