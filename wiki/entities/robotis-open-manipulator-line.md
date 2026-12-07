---
type: entity
tags: [manipulator, arm, gripper, ros, robotis, open-source]
status: complete
updated: 2026-12-07
related:
  - ./robotis.md
  - ./dynamixel-sdk.md
  - ./robotis-ai-worker.md
  - ./cyclo-lab.md
  - ./robotis-mujoco-menagerie.md
  - ../tasks/manipulation.md
  - ../overview/robot-open-source-wechat-issue01-curator.md
  - ../concepts/ros2-basics.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ./awesome-physical-ai-natnew.md
  - ../overview/robot-open-source-wechat-githubstore-18-projects.md
sources:
  - ../../sources/repos/open_manipulator_robotis.md
  - ../../sources/blogs/wechat_jixie_robot_open_source_treasury_issue01_10_robots.md
  - ../../sources/repos/robotis-git.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/blogs/wechat_githubstore_18_open_source_robot_projects.md
summary: "ROBOTIS 开源机械臂/手产品线（OpenMANIPULATOR-X/P、Manipulator-H、RH-P12-RN 等）：文档在 eManual 分系列维护，代码集中在 ROBOTIS-GIT 组织；Physical AI 侧见 OMY 与 cyclo_lab。"
original:
  - ../../sources/repos/open_manipulator_robotis.md
---

# ROBOTIS 机械臂 / 手（OpenMANIPULATOR 等）

## 一句话定义

**ROBOTIS** 在 **OpenMANIPULATOR** 品牌下维护多条 **开源机械臂与夹爪** 产品线（如 **OpenMANIPULATOR-X / P**、**Manipulator-H**、**RH-P12-RN** 等）：每条线在 **[eManual](https://emanual.robotis.com/docs/en/platform/openmanipulator_x/overview/)** 独立成章；源码与示例仓库分布在 **[ROBOTIS-GIT](https://github.com/ROBOTIS-GIT)** 组织。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Manipulation | Robot Manipulation | 抓取、移动、操作物体的任务总称 |
| ROS 2 | Robot Operating System 2 | 机器人系统集成与通信的常用中间件 |

## 为什么重要

- **ROS 教学与实验台常客**：与 TurtleBot3、OpenCR 控制板生态互通，适合作为 **操作 + 移动底座** 组合实验的硬件锚点。
- **型号矩阵复杂**：X 与 P、H 系列在自由度、负载与价格带上不同，选型应以 **当前 eManual 规格表** 为准。

## 核心原理 · 开源入口（策展摘录）

| 系列 | eManual 入口（示例） |
|------|----------------------|
| OpenMANIPULATOR-X | [overview](https://emanual.robotis.com/docs/en/platform/openmanipulator_x/overview/) |
| OpenMANIPULATOR-P | [overview](https://emanual.robotis.com/docs/en/platform/openmanipulator_p/overview/) |
| Manipulator-H | [introduction](https://emanual.robotis.com/docs/en/platform/manipulator_h/introduction/) |
| RH-P12-RN | [overview](https://emanual.robotis.com/docs/en/platform/rh_p12_rn/) |
| 组织 GitHub | [ROBOTIS-GIT](https://github.com/ROBOTIS-GIT) |

## 机制与架构图

```mermaid
flowchart TD
    E["eManual 分系列文档 (X / P / H / RH-P12-RN)"] --> C["ROBOTIS-GIT 源码与 Dynamixel SDK"]
    C --> H["OpenMANIPULATOR 机械臂与夹爪"]
    H -->|"与 TurtleBot3 / OpenCR 互通"| M["ROS 2 操作与移动底座实验"]
    H -->|"Physical AI 延展 (OMY)"| P["MuJoCo Menagerie 与 cyclo_lab"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant A as 主程序
  participant B as QApplication
  participant C as MainWindow
  participant D as QNode
  participant E as MoveIt 接口
  A->>B: 构造 Qt 应用
  A->>C: 构造并显示主窗口
  C->>D: 调用 init 初始化 ROS 2 节点
  D->>E: 创建 arm 与 gripper MoveGroupInterface
  D->>D: 启动 executor 线程
  A->>B: 进入 Qt 事件循环
```

以 OpenMANIPULATOR-X ROS 2 图形客户端为例，Qt 事件循环与 ROS executor 独立运行。

> 核对依据（2026-12-07）：[`ROBOTIS-GIT/open_manipulator@1938884c`](https://github.com/ROBOTIS-GIT/open_manipulator/tree/1938884c7697fb3e9e5aefaea307f5b570dd6fa0) 的 [`README.md`](https://github.com/ROBOTIS-GIT/open_manipulator/blob/1938884c7697fb3e9e5aefaea307f5b570dd6fa0/README.md)、[`open_manipulator_gui/src/open_manipulator_x/main.cpp`](https://github.com/ROBOTIS-GIT/open_manipulator/blob/1938884c7697fb3e9e5aefaea307f5b570dd6fa0/open_manipulator_gui/src/open_manipulator_x/main.cpp)、[`open_manipulator_gui/src/open_manipulator_x/main_window.cpp`](https://github.com/ROBOTIS-GIT/open_manipulator/blob/1938884c7697fb3e9e5aefaea307f5b570dd6fa0/open_manipulator_gui/src/open_manipulator_x/main_window.cpp)、[`open_manipulator_gui/src/open_manipulator_x/qnode.cpp`](https://github.com/ROBOTIS-GIT/open_manipulator/blob/1938884c7697fb3e9e5aefaea307f5b570dd6fa0/open_manipulator_gui/src/open_manipulator_x/qnode.cpp)。

## 工程实践

按具体 OMX 或 OMY 型号选择启动包和关节描述，首先核对控制和驱动依赖。

## 局限

各 OpenMANIPULATOR 型号的结构和控制包分开维护。切换型号时重新核对关节数、执行器及动作接口。

## 关联页面

- [ROBOTIS 组织 hub](./robotis.md)
- [Dynamixel SDK](./dynamixel-sdk.md) · [cyclo_lab](./cyclo-lab.md) · [MuJoCo Menagerie](./robotis-mujoco-menagerie.md)
- [AI Worker](./robotis-ai-worker.md)（半人形 Physical AI 对照）
- [Manipulation](../tasks/manipulation.md)
- [ROS 2 基础](../concepts/ros2-basics.md)
- [机器人开源宝库（微信策展第01期）索引](../overview/robot-open-source-wechat-issue01-curator.md)

- [机器人操作系统与末端执行器](../methods/robotic-manipulation-systems.md)：了解机械臂、末端与控制接口。

## 推荐继续阅读

- [ROBOTIS 下载中心](https://en.robotis.com/service/downloadpage.php?ca_id=70c0)（图纸与固件，以官网为准）
- [open_manipulator 仓](https://github.com/ROBOTIS-GIT/open_manipulator)（含 AI Manipulator / OMY 叙事）

## 参考来源

- [ROBOTIS OpenMANIPULATOR](../../sources/repos/open_manipulator_robotis.md)

- [wechat_jixie_robot_open_source_treasury_issue01_10_robots.md](../../sources/blogs/wechat_jixie_robot_open_source_treasury_issue01_10_robots.md)
- [sources/repos/robotis-git.md](../../sources/repos/robotis-git.md)
- [wechat_githubstore_18_open_source_robot_projects.md](../../sources/blogs/wechat_githubstore_18_open_source_robot_projects.md)（GitHubStore 18 个开源项目清单收录；索引见 [机器人开源项目 18 例](../overview/robot-open-source-wechat-githubstore-18-projects.md)）
