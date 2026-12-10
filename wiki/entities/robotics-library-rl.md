---
type: entity
project_id: robotics-library-rl
tags:
  - kinematics
  - dynamics
  - motion-planning
  - cpp
  - library
  - independent
status: complete
updated: 2026-12-10
code: https://github.com/roboticslibrary/rl
related:
  - ../entities/pinocchio.md
  - ../entities/ompl.md
  - ../methods/trajectory-optimization.md
  - ../overview/cpp-motion-control-open-source-libraries-map.md
sources:
  - ../../sources/repos/robotics_library_rl.md
  - ../../sources/blogs/wechat_qt_adventure_cpp_motion_control_libs_2026-11-02.md
summary: "Robotics Library（RL）是自包含的 C++ 库，覆盖刚体运动学与动力学、运动规划与控制：空间向量代数、多体系统、硬件抽象、路径规划、碰撞检测与可视化，支持 Linux / macOS / Windows，BSD 许可、商用免费。"
original: ../../sources/repos/robotics_library_rl.md
---

# Robotics Library（RL）

**Robotics Library（RL）**（[https://github.com/roboticslibrary/rl](https://github.com/roboticslibrary/rl)）是 [Qt历险记《C/C++ 运动控制开源库分类整理》](https://mp.weixin.qq.com/s/RIXXIltQ0ABoBO_OVLZTZw) 中「机器人动力学 / 整机控制库」一类的项目。本页以**一手资料**为准，文章说法放在「文章说法核对」里对照。

## 一句话定义

**Robotics Library（RL）是自包含的 C++ 库，覆盖刚体运动学与动力学、运动规划与控制：空间向量代数、多体系统、硬件抽象、路径规划、碰撞检测与可视化，支持 Linux / macOS / Windows，BSD 许可、商用免费。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| OTG | Online Trajectory Generation | 在线轨迹生成 |
| PTP | Point-To-Point | 点到点运动 |

## 为什么重要

- 在文章的选型建议里属于「机器人动力学 / 整机控制库」；横向对比见 [C/C++ 运动控制开源库地图：轨迹生成、动力学、工业总线与 ROS 栈（一手资料核对版）](../overview/cpp-motion-control-open-source-libraries-map.md)。

## 一手资料

| 项 | 内容 |
|----|------|
| **仓库 / 官方来源** | [https://github.com/roboticslibrary/rl](https://github.com/roboticslibrary/rl) |
| **许可（核查）** | BSD-2-Clause（LICENSE.md；README「All source code files of RL are licensed under the permissive BSD 2-clause license」） |
| **最近提交** | 2025-04-15 |
| **论文 / 文档** | 官方站点 roboticslibrary.org；本次未核对论文 |

**一手描述：** README：self-contained C++ library for rigid body kinematics and dynamics, motion planning, and control；spatial vector algebra、multibody systems、hardware abstraction、path planning、collision detection、visualization；用 CMake，可用 Clang / GCC / Visual Studio 编译。

## 文章说法核对

- **文章：** C++；BSD（商用免费）；运动学 + 动力学 + 碰撞检测 + 路径规划 + 可视化，独立库不强制 ROS；机械臂离线 / 在线规划，Windows + Linux 实时内核都支持。
- 许可：README 写明为 **BSD 2-clause**（文章只写「BSD」）。
- 「Windows + Linux 实时内核都支持」：README 只说明可在 Linux / macOS / Windows 上运行，**未提及实时内核**；该点来自文章，未核实。
- 仓库最近提交 2025-04-15，相对其他项目更新较慢。

## 核心原理：机制与架构图

```mermaid
flowchart TD
    RL["Robotics Library (自包含 C++ 库, CMake)"] --> M1["运动学与动力学 (空间向量代数 / 多体系统)"]
    RL --> M2["规划与检测 (路径规划 / 碰撞检测)"]
    RL --> M3["系统支持 (硬件抽象 / 可视化)"]
    M1 --> App["机械臂离线/在线规划与整机控制 (Linux / macOS / Windows)"]
    M2 --> App
    M3 --> App
```

## 源码运行时序图

依据 `roboticslibrary/rl` `CMakeLists.txt`、`demos/rlAxisControllerDemo/rlAxisControllerDemo.cpp` 与 `demos/rlCoachKin/MainWindow.cpp`，展示运动学/规划建模与控制器下发轨迹的典型调用流。

```mermaid
sequenceDiagram
  autonumber
  participant Demo as "rlAxisControllerDemo / rlCoachKin"
  participant XML as "rl::kin/mdl::XmlFactory & rl::sg"
  participant Plan as "rl::math::Spline / rl::plan"
  participant HAL as "rl::hal (Coach / UniversalRobotsRtde)"
  Demo->>XML: 加载机器人 XML 运动学与碰撞几何描述
  Demo->>Plan: 计算多项式/梯形轨迹或碰撞检测规划路径
  Plan-->>Demo: 离散关节位置/速度指令序列 q(t)
  loop 实时插补步长
    Demo->>HAL: setJointPosition(q) 并步进通信周期
    HAL-->>Demo: step() 与当前关节反馈读取
  end
```

## 工程实践与局限

- **工程构建与许可：** 仓库以 CMake 管理模块与示例，源码总体采用 **BSD-2-Clause** 许可；通过 `demos/rlAxisControllerDemo` 可用 `Coach` 仿真端口先验证轨迹插补再切 `UniversalRobotsRtde` 等硬件驱动。
- **局限与边界：** `roboticslibrary/rl` 专注刚体运动学/动力学、碰撞与路径规划组件，大型示例另拆在独立 `roboticslibrary/rl-examples` 仓库；使用 Qt/OpenInventor GUI 示例时需安装对应的 Qt 与 Coin/SoQt 依赖。

## 关联页面

- [pinocchio](../entities/pinocchio.md)
- [ompl](../entities/ompl.md)
- [trajectory-optimization](../methods/trajectory-optimization.md)
- [cpp-motion-control-open-source-libraries-map](../overview/cpp-motion-control-open-source-libraries-map.md)
- [Robot Control System Architecture · 机器人控制系统架构](../methods/robot-control-architecture.md)：理解 Robotics Library 将运动学动力学、碰撞检测、路径规划与硬件抽象整合为自包含 C++ 控制库的系统架构。

## 参考来源

- [robotics_library_rl.md](../../sources/repos/robotics_library_rl.md)
- [wechat_qt_adventure_cpp_motion_control_libs_2026-11-02.md](../../sources/blogs/wechat_qt_adventure_cpp_motion_control_libs_2026-11-02.md)
- [原文（微信公众号）](https://mp.weixin.qq.com/s/RIXXIltQ0ABoBO_OVLZTZw)

## 推荐继续阅读

- [Robotics Library 官方仓库](https://github.com/roboticslibrary/rl)
- [RL Examples 扩展示例仓](https://github.com/roboticslibrary/rl-examples)
