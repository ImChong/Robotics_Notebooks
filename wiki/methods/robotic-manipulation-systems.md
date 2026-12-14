---
type: method
tags: [manipulation, robotics, hardware]
status: complete
updated: 2026-12-14
summary: "将机械臂、末端执行器、感知和控制接口组合为可执行的物体操作系统。"
sources:
  - ../../sources/blogs/toru-lin-setting-up-a-robot-manipulator-2026-10-17.md
  - ../../sources/sites/methods-primary-robotic-manipulation-systems-2026-11-26.md
  - ../../sources/sites/industrial-manipulator-commissioning-primary-2026-12-10.md
  - ../../sources/blogs/wechat_zanehub_industrial_manipulator_workflow_2026-12-10.md
original:
  - ../../sources/blogs/toru-lin-setting-up-a-robot-manipulator-2026-10-17.md
  - ../../sources/sites/methods-primary-robotic-manipulation-systems-2026-11-26.md
  - ../../sources/sites/industrial-manipulator-commissioning-primary-2026-12-10.md
related:
  - ../entities/lerobot.md
  - ../concepts/whole-body-control.md
  - ../tasks/manipulation.md
  - robot-visual-perception.md
  - ../concepts/hand-eye-calibration.md
---

# Robotic Manipulation Systems · 机器人操作系统与末端执行器

## 一句话定义

将机械臂、末端执行器、感知和控制接口组合为可执行的物体操作系统。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| TCP | Tool Center Point | 工具的参考点与坐标系 |
| PSM | Planning Scene Monitor | 维护规划中的机器人状态与环境几何 |
| DoF | Degrees of Freedom | 独立运动自由度 |

## 为什么重要

物体操作把机械选型、感知、运动规划和执行验收连在一起。仅有可达位姿或无碰路径不能证明夹持稳定、动作及时或装配成功。

## 主要技术路线（核心机制）

1. MoveIt 以规划场景描述机器人与环境，并用 PSM 同步机器人状态、传感器占用图和应用加入的物体。规划请求以当前状态、目标和约束为输入，输出受关节速度及加速度约束的时序轨迹，而不只是路径。
2. 对机械臂和抓手分别验证轨迹、夹持动作和回馈。MoveIt 的控制器接入文档分别说明 `FollowJointTrajectory` 与 `GripperCommand`；接触阶段是否需要力控取决于任务和实际低层控制器。

### 流程总览

```mermaid
flowchart LR
  task["目标物体与任务成功判据"]
  scene["机器人状态与环境场景"]
  plan["碰撞与约束下的轨迹"]
  arm["机械臂轨迹执行"]
  grip["夹爪状态与接触信号"]
  test["执行反馈与任务验收"]
  task --> plan
  scene --> plan --> arm --> test
  grip --> test
  test --> scene
```

### 工业机械臂工作站六步交付 · Industrial Manipulator Workcell Commissioning

| 环节 | 交付物 | 先核查什么 |
|---|---|---|
| 运动学建模 | 本体与工具几何、关节顺序与极限 | 用已知关节位姿验证正解；逆解检查构型、限位与奇异区，不假设解唯一。 |
| 标定 | 关节基准及基座、工件、法兰、工具、相机间的变换 | 先区分回零、TCP 与相机外参；用留出的测点单独验证，别拿拟合残差冒充作业误差。 |
| 作业编程 | 稳定构型的示教点或离线程序，以及工艺事件 | 简单点位可示教；复杂轮廓可用离线工具检查可达性、扫掠空间和信号时序，现场仍需对齐参考系。 |
| 轨迹生成 | 受位置、速度、加速度等限制的时序轨迹 | PolyScope 的 MoveJ 不保证 TCP 直线，MoveL 才约束 TCP 线性；时间参数化后复核路径容差和碰撞。 |
| 视觉引导 | 变换到机器人参考系的工件位姿与可信度 | 平面映射只在已标定的平面及工作范围内有效；高度变化或六维定位应使用相应的相机几何和[手眼标定](../concepts/hand-eye-calibration.md)。无有效观测则按工艺约定处理，不盲用旧偏移。 |
| 现场验收 | 空运行记录、工艺试件与带负载的周期数据 | 分别测绝对偏差、重复性、最终工艺质量及节拍；还要演练超时、视觉失效与恢复。机器人性能测试与整站工艺验收不是一回事。 |

```mermaid
flowchart LR
  model["建模：关节与工装"]
  cal["标定：坐标和工具"]
  task["编程：目标及工艺事件"]
  vision["视觉：带可信度的工件位姿"]
  traj["规划：几何路径与时间约束"]
  test["执行与验收：精度、质量、节拍"]
  model --> cal --> task --> traj --> test
  cal --> vision --> traj
  test -->|按误差来源复查| cal
  test -->|按节拍与工艺偏差修订| task
```

这是一条工程验收链，不是厂商软件的源码时序。视觉与规划的先后依实际系统而定：静态目标可以先离线规划，识别到工件偏移后再更新目标并复核；在线跟踪则必须考虑观测和控制时序。可用学习模型补强识别或目标选择，但输出仍需明确坐标、时间戳、失效行为和可接受偏差。

### 第一个固定式学习工位 · First Fixed-Base Robot Learning Workcell

[Toru Lin 的搭建指南](../../sources/blogs/toru-lin-setting-up-a-robot-manipulator-2026-10-17.md)讲的是如何完成第一次可重复的采集、训练和评测，而不是交付工业产线。选型从一个可复位的任务开始：低成本桌面可以用同构主从臂与 [LeRobot](../entities/lerobot.md) 先跑通抓放；需要复用已有研究资产时，可以参考 [DROID 工位](https://droid-dataset.github.io/droid/docs/hardware-setup)，但数据和模型的兼容性仍由相机、标定、末端和动作接口决定，型号相同不保证零样本迁移。

```mermaid
flowchart LR
  goal["挑一个易复位、可判成功的任务"] --> fit["对齐机械、电气、观测与动作接口"]
  fit --> check["按厂商要求验收设备、急停和限位"]
  check --> cal["核查工具坐标、相机和遥操作映射"]
  cal --> replay["录制并回放一条示范"]
  replay --> train["采集、训练并记录版本"]
  train --> eval["固定起点、超时和成功判据后评测"]
  eval -->|按失败类型复核| cal
```

| 阶段 | 最小验收证据 |
|---|---|
| 装配与接入 | 核对实际作业姿态下的负载余量（含夹具和传感器），核对电源、通信和相机接口。记录驱动及固件版本。急停、限位与工作空间按具体设备手册和现场风险评估验证。 |
| 标定与回放 | 明确关节顺序、正负号、四元数顺序、长度单位和夹爪开闭编码；记录相机序列号及安装位置。先录一条、回放一条，确认图像与动作能对齐。 |
| 训练与验收 | 先用容易复位的抓放任务闭环。在运行前固定回合数、起始分布、超时和成功判据；逐回合记录，并把新位置、物体或光照条件单列。用实际回合选择检查点，而非只看验证损失。 |

作者的预算和工期是经验估计，不是报价或交付承诺。此图描述工位验收流程，不是单一软件的源码时序。

## 工程实践

- 固定末端、负载、TCP、夹具和场景物体的尺寸，用空载加低速试运行核对关节顺序、轨迹起点与场景同步。
- 按对齐、接近、夹持、搬运和放置分阶段验收；记录夹持滑移、对象姿态误差、停顿、超时以及恢复结果，排查成功率下降究竟来自感知、规划还是抓手。

## 局限与风险

规划等效几何与真实软体、摩擦和夹持力不同。几何无碰不等同于稳定抓取；可控性、检测到的接触和急停需由独立硬件及控制链保证。

## 关联页面

- [LeRobot](../entities/lerobot.md)：桌面工位遥操、数据录制与策略验证。

- [全身控制](../concepts/whole-body-control.md)
- [机器人操作](../tasks/manipulation.md)
- [机器人视觉感知](robot-visual-perception.md)
- [手眼标定](../concepts/hand-eye-calibration.md)

## 参考来源

- [Toru Lin 固定式机械臂搭建指南与核对记录](../../sources/blogs/toru-lin-setting-up-a-robot-manipulator-2026-10-17.md)

- [方法一手资料与核对范围](../../sources/sites/methods-primary-robotic-manipulation-systems-2026-11-26.md)

- [工业机械臂一手文档及核对口径](../../sources/sites/industrial-manipulator-commissioning-primary-2026-12-10.md)
- [Zane Hub 六环节工程经验综述](../../sources/blogs/wechat_zanehub_industrial_manipulator_workflow_2026-12-10.md)

## 推荐继续阅读

- [MoveIt Planning Scene Monitor](https://moveit.picknik.ai/main/doc/concepts/planning_scene_monitor.html)
- [MoveIt Motion Planning](https://moveit.picknik.ai/main/doc/concepts/motion_planning.html)
- [MoveIt Low Level Controllers](https://moveit.picknik.ai/main/doc/examples/controller_configuration/controller_configuration_tutorial.html)
