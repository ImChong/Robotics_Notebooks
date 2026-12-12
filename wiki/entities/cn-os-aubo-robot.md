---
type: entity
tags: [repo, china-embodied-opensource, open-source, project]
status: complete
updated: 2026-12-12
related:
  - ../overview/china-domestic-embodied-opensource-76-companies-technology-map.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/china-domestic-opensource-424-coverage.md
sources:
  - ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
  - ../../sources/repos/aubo_robot.md
summary: "为多款遨博机器人提供 ROS 1 驱动、MoveIt 规划配置与轨迹动作接口。"
institutions:
  - aubo
original:
  - ../../sources/repos/aubo_robot.md
---

# AUBO Robot ROS packages｜遨博机器人 ROS 1 接入

## 一句话定义

为多款遨博机器人提供 ROS 1 驱动、MoveIt 规划配置与轨迹动作接口。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| ROS | Robot Operating System | 组织机器人节点与消息 |
| SDK | Software Development Kit | 软件接口和开发示例 |
| RViz | ROS Visualization | 轨迹与机器人交互显示工具 |

## 为什么重要

MoveIt 中规划成功和机器人执行完成是两个证据。

- 收录于 [国内具身智能开源全景（76 家 · 424 项）](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md) 的 **第五层** 分组。

## 核心原理

i5 launch 虽声明 sim 却无条件启动模拟器与驱动；真实接口的条件分组被注释。JointTrajectoryAction 单独提供动作接口。

| 字段 | 内容 |
|------|------|
| 机构 | 遨博智能 |
| 类别 | 工程与工具 |
| 官方组织 | https://github.com/AuboRobot、https://gitee.com/aubo-nxrobo |

## 工程实践

运行前确认实际拉起的节点、命令话题及目标设备，不能用 sim 参数判断存在隔离；分别测试规划结果与设备反馈。

固定 [源码快照](https://github.com/AuboRobot/aubo_robot/tree/32210c0b465bc4eef4de01a0917a878c3b24e799) 核对配置和公开接口，再进入仿真或实机验证。

## 局限与风险

本次仅静态核对 ROS 1 i5 路线，不推断 ROS 2 兼容性、厂商库内部或实机安全。

许可：根目录为三条款 BSD 文本，厂商库与第三方包另核对。 本次仅静态核对。

## 源码运行时序图

入口：`roslaunch aubo_i5_moveit_config moveit_planning_execution.launch sim:=false robot_ip:=<控制器 IP>`（以 i5 为例，各型号 `<robot>_moveit_config` 同构；`sim` 参数在该 launch 内被声明但节点启动并不依赖它）

```mermaid
sequenceDiagram
    participant L as moveit_planning_execution.launch
    participant MG as move_group (MoveIt)
    participant JTA as aubo_joint_trajectory_action (aubo_controller/src/joint_trajectory_action.cpp)
    participant Sim as aubo_robot_simulator (aubo_controller/script/aubo_controller/aubo_robot_simulator, Python)
    participant Drv as aubo_driver (aubo_driver/src/aubo_driver.cpp)
    participant Ctl as AUBO 控制器 (auborobotcontroller 库, robotService* TCP 接口)

    L->>Sim: 启动 aubo_robot_simulator
    L->>JTA: 启动 aubo_joint_trajectory_action（follow_joint_trajectory 动作服务）
    L->>Drv: 启动 aubo_driver，参数 /server_host = robot_ip
    L->>MG: include move_group.launch（controllers.yaml: aubo_i5_controller / FollowJointTrajectory）
    Drv->>Ctl: run() → connectToRobotController：robotServiceLogin（send / receive / mac_size 三路）
    Drv->>Ctl: robotServiceEnterTcp2CanbusMode（切到 ROS 控制，control_option_ = RosMoveIt）
    Drv->>Drv: createTimer(timerCallback)，起 publishWaypointToRobot 线程
    loop 定时 timerCallback
        Drv->>Ctl: robotServiceGetCurrentWaypointInfo
        Drv-->>JTA: 发布 joint_states / feedback_states / robot_status
        Drv-->>Sim: 发布 /aubo_driver/rib_status、/aubo_driver/real_pose
    end
    MG->>JTA: FollowJointTrajectory goal（goalCB）
    JTA->>Sim: 发布 joint_path_command（JointTrajectory）
    Sim->>Sim: trajectory_callback：缩放速度、add_motion_waypoint；_motion_worker 五次多项式插值
    Sim->>Drv: 发布 moveItController_cmd（JointTrajectoryPoint）
    Drv->>Drv: moveItPosCallback 入 buf_queue_，积累后 start_move_
    loop driver_node.cpp main 循环：updateControlStatus（UPDATE_RATE_）
        Drv->>Drv: setRobotJointsByMoveIt：buf_queue_ 出队 → ros_motion_queue_
        Drv->>Ctl: publishWaypointToRobot 线程：robotServiceSetRobotPosData2Canbus
    end
    Note over Drv,Ctl: 急停 / 保护停止时，驱动发布 aubo_driver/cancel_trajectory 并按 otgVelocityMode 减速后清空缓冲
```

图依据：AuboRobot/aubo_robot@32210c0，读过 `README.md`、`aubo_robot/aubo_i5_moveit_config/launch/moveit_planning_execution.launch`、`move_group.launch`、`config/controllers.yaml`、`aubo_robot/aubo_driver/src/aubo_driver.cpp`、`driver_node.cpp`、`aubo_driver/CMakeLists.txt`、`aubo_robot/aubo_controller/CMakeLists.txt`、`aubo_controller/script/aubo_controller/aubo_robot_simulator`、`aubo_controller/src/joint_trajectory_action.cpp`（局部）。`robotService*` 来自预编译库 `auborobotcontroller`，其内部未读。

## 关联页面

- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [机器人软件系统集成](../methods/robot-software-integration.md)：对照相关方法与适用场景。
- [Manipulation](../tasks/manipulation.md)：对照相关方法与适用场景。

## 参考来源

- [aubo_robot 源码归档](../../sources/repos/aubo_robot.md)（<https://github.com/AuboRobot/aubo_robot>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)
- 本轮固定源码、核对范围与边界见上方原始归档。

## 推荐继续阅读

- [遨博智能 官方组织](https://github.com/AuboRobot)
