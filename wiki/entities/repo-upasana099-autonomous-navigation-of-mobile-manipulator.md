---
type: entity
status: complete
project_id: repo-upasana099-autonomous-navigation-of-mobile-manipulator
updated: '2026-12-10'
tags:
- repo
- github
summary: upasana099/Autonomous-Navigation-of-Mobile-Manipulator 的独立仓库级详情；基于 ROS、Gazebo、Hector SLAM、AMCL 与 MoveIt 的移动操作臂仿真项目文档与工作空间归档。
code: https://github.com/upasana099/Autonomous-Navigation-of-Mobile-Manipulator
repository_owner: upasana099
original:
- ../../sources/repos/repo-upasana099-autonomous-navigation-of-mobile-manipulator.md
sources:
- ../../sources/repos/repo-upasana099-autonomous-navigation-of-mobile-manipulator.md
related:
- ../methods/robot-navigation-workflow.md
- ../methods/robot-state-estimation-workflow.md
---

# Autonomous-Navigation-of-Mobile-Manipulator 仓库详情 | upasana099/Autonomous-Navigation-of-Mobile-Manipulator

## 一句话定义

`upasana099/Autonomous-Navigation-of-Mobile-Manipulator` 是记录并打包了移动操作臂（四轮移动底盘 + 五连杆机械臂）在 ROS、Gazebo、SLAM 导航栈与 MoveIt 下完成自主导航及目标抓取仿真的课程/个人工程仓库。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| URDF | Unified Robot Description Format | 分别描述移动底盘、五连杆机械臂与激光雷达的机器人模型格式 |
| SLAM | Simultaneous Localization and Mapping | README 选用的 Hector SLAM 二维激光建图方案 |
| EKF | Extended Kalman Filter | `robot_pose_ekf` 融合 IMU 与里程计提升定位精度的滤波器 |
| AMCL | Adaptive Monte Carlo Localization | 导航阶段在已知地图中执行的自适应蒙特卡洛定位算法 |

## 为什么重要

该仓库呈现了一个典型教学与工程原型如何把移动机器人自主导航栈（激光雷达 + Hector SLAM + EKF + AMCL + 全局/局部代价地图）与机械臂运动规划栈（SolidWorks 建模 + 正逆运动学 + MoveIt）拼接在同一套 Gazebo 世界（邮局/仓储环境）中，并直观暴露了负载抓取对移动底盘产生的反作用后推等动力学耦合现象。

## 核心机制与资料入口

从固定提交的仓库文件结构看，项目代码以整包 `catkin_ws.zip` 形式存储，具体技术模块仅通过 `README.md` 逐节说明：

1. **复合本体建模与控制（第 1–3 节）**：分别构建 4 轮移动底盘 URDF（含速度指令 GUI）与 5 连杆机械臂 URDF（SolidWorks 修改末端执行器以适配旋钮/开关转动），再合并至同一 Gazebo 仿真启动配置，并编写 Python 正运动学服务-客户端节点下发关节角度。
2. **ROS 导航栈集成（第 4–5 节）**：在机器人 URDF 中加入 Gazebo LiDAR 插件与 IMU，使用 Hector SLAM 离线构建环境地图；配置全局/局部代价地图，配合 `robot_pose_ekf` 与 AMCL 实现平面定位，并编写 C++ 导航脚本按目标点避障通行。
3. **物体建模与 MoveIt 操作（第 6–7 节）**：在 SolidWorks 中制作轮子与开关 URDF 并调优动力学参数使其在 Gazebo 中稳定生成，通过 MoveIt 配置规划组、末端执行器与 `ros_control` 执行抓举动作。

### 项目流程

```mermaid
flowchart LR
    A["底盘与5连杆臂 URDF + 传感器配置"] --> B["Gazebo 邮局/仓储仿真世界"]
    B --> C["Hector SLAM 建图与 EKF / AMCL 定位"]
    C --> D["全局/局部代价地图导航抵达目标"]
    D --> E["MoveIt 规划与正逆运动学抓举开关"]
```

## 源码运行时序图

**不适用**：本仓库在固定提交下仅包含 `README.md`、`LICENSE` 与未解压的二进制归档 `catkin_ws.zip`，仓库源码树中未直接展开可审阅的 ROS 节点、launch 文件或控制脚本源码，故无法基于已核对源码绘制可核验的运行时序图。

## 工程实践

- **需先解压工作空间归档**：实际构建或检查具体 launch 文件、URDF 与 C++/Python 节点时，需先解压 `catkin_ws.zip` 并核对其内部功能包名称及 ROS 版本依赖（从 `robot_pose_ekf`、Hector SLAM 与 Gazebo 架构判断面向 ROS 1）。
- **关注操作-底盘动力学耦合**：作者在仿真结果中特别指出，当机械臂抓举较重开关时，载荷反作用力会向后推动移动底盘，实操规划需考虑底盘锁止或全身稳定性约束。
- **MIT 许可**：仓库根目录 `LICENSE` 声明采用 MIT 协议。

## 局限

本文档仅在固定提交 `43a36c6` 核对了 `README.md`、`LICENSE` 及根目录文件列表，未下载并解压 `catkin_ws.zip` 审阅内部源码、依赖版本或 launch 文件，也未运行 Gazebo 与 MoveIt 仿真测试。

## 关联页面

- [robot-navigation-workflow](../methods/robot-navigation-workflow.md)
- [robot-state-estimation-workflow](../methods/robot-state-estimation-workflow.md)

## 参考来源

- [上游 GitHub](https://github.com/upasana099/Autonomous-Navigation-of-Mobile-Manipulator)
- [核对的 README](https://github.com/upasana099/Autonomous-Navigation-of-Mobile-Manipulator/blob/43a36c616c17bd91c7be7231e15b2b536b9d05b1/README.md)
- [MIT 许可文件](https://github.com/upasana099/Autonomous-Navigation-of-Mobile-Manipulator/blob/43a36c616c17bd91c7be7231e15b2b536b9d05b1/LICENSE)
- [档案与版本信息](../../sources/repos/repo-upasana099-autonomous-navigation-of-mobile-manipulator.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
