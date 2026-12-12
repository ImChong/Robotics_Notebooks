---
type: entity
tags: [repo, china-embodied-opensource, project]
status: complete
updated: 2026-12-12
related:
  - ../overview/china-domestic-embodied-opensource-76-companies-technology-map.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/china-domestic-opensource-424-coverage.md
sources:
  - ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
  - ../../sources/repos/jaka_ros2.md
summary: "提供节卡控制器的 ROS 2 服务、机器人描述及独立 MoveIt 2 路径。"
institutions:
  - jaka
original:
  - ../../sources/repos/jaka_ros2.md
---

# JAKA ROS 2 Driver｜节卡机械臂 ROS 2 驱动

## 一句话定义

提供节卡控制器的 ROS 2 服务、机器人描述及独立 MoveIt 2 路径。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| ROS | Robot Operating System | 运行驱动和规划节点 |
| SDK | Software Development Kit | 厂商底层接口 |
| FK | Forward Kinematics | 从关节值计算位姿 |

## 为什么重要

同一台设备上的功能服务和 MoveIt 真机路径不应并开；README 将其列为前置条件。

- 收录于 [国内具身智能开源全景（76 家 · 424 项）](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md) 的 **第五层** 分组。

## 核心原理

robot_start 启动驱动节点；驱动注册关节、直线和运动学服务并把请求转交厂商 SDK。

| 字段 | 内容 |
|------|------|
| 机构 | 节卡机器人 |
| 类别 | 工程与工具 |
| 官方组织 | https://github.com/JAKARobotics |

## 工程实践

固定 Ubuntu 22.04/ROS 2 Humble 的快照假设，区分关节弧度和笛卡尔毫米，选择与真机匹配的模型。

固定 [源码快照](https://github.com/JAKARobotics/jaka_ros2/tree/f6b28c6be93f289f101c6cc3907caf7804fb1a47) 核对配置和公开接口，再进入仿真或实机验证。

## 局限与风险

预编译 libjakaAPI.so 内部未审计；配置默认行为不是跨发行版兼容性或实时保证。

许可：固定快照无根许可；驱动包清单还是 TODO，不假定公开源码可以再分发。 本次仅静态核对。

## 源码运行时序图

`jaka_ros2` 的运行时是 C++ 的 `jaka_driver` 节点，经闭源的预编译 `libjakaAPI.so`（`jaka_driver/lib/`，`JAKAZuRobot robot` 对象）与控制器通信。`jaka_driver` 与 MoveIt 路径互斥（README 要求不能同时运行）。

### 路径一：服务式驱动

入口：`ros2 launch jaka_driver robot_start.launch.py ip:=<robot_ip>`，然后用 `ros2 service call` 调服务。

```mermaid
sequenceDiagram
    participant U as 用户终端
    participant L as jaka_driver/launch/robot_start.launch.py
    participant D as jaka_driver.cpp main() 节点 jaka_driver
    participant T as 线程 get_conn_scoket_state
    participant S as libjakaAPI.so（JAKAZuRobot robot）
    participant C as JAKA 控制器

    U->>L: ros2 launch ... ip:=<robot_ip>
    L->>D: 启动节点，参数 ip
    D->>D: declare_parameter("ip")，创建 /jaka_driver/* 服务与 3 个状态话题发布器
    D->>T: 起线程轮询状态，MultiThreadedExecutor(3 线程) spin
    U->>D: /jaka_driver/login（Trigger）
    D->>S: robot.login_in(robot_ip)，set_status_data_update_time_interval(100)
    S->>C: 建立 SDK 连接
    U->>D: /jaka_driver/power_on 再 /jaka_driver/enable_robot
    D->>S: robot.power_on()、robot.enable_robot()
    loop 已登录时每 100 ms
        T->>S: get_joint_position()
        T-->>U: 发布 /jaka_driver/tool_position、joint_position、robot_states
    end
    U->>D: /jaka_driver/joint_move（jaka_msgs/srv/Move）
    D->>S: robot.joint_move(&joint_pose, ABS, 阻塞, speed, accel, tol)
    S->>C: 运动指令
    D-->>U: response.ret / message
```

### 路径二：MoveIt 2 轨迹执行

入口：`ros2 launch jaka_planner moveit_server.launch.py ip:=<robot_ip> model:=<robot_model>`，再 `ros2 launch jaka_<robot_model>_moveit_config demo.launch.py` 打开 RViz。

```mermaid
sequenceDiagram
    participant M as MoveIt 2 / RViz（jaka_<model>_moveit_config）
    participant P as jaka_planner/src/moveit_server.cpp main()
    participant S as libjakaAPI.so（robot）

    P->>S: login_in(ip)，servo_move_enable(false)，servo_move_use_joint_LPF(0.5)
    P->>S: power_on()（等待 8 s），enable_robot()（等待 4 s）
    P->>P: 创建 /joint_states 发布器与 /jaka_<model>_controller/follow_joint_trajectory 动作服务器
    loop 主循环约 125 Hz
        P->>S: get_joint_position（joint_states_callback）
        P-->>M: 发布 /joint_states
    end
    M->>P: FollowJointTrajectory 目标（Plan and Execute）
    P->>S: servo_move_enable(true)
    loop 轨迹点 i = 1..N-1
        P->>S: servo_j(关节目标, ABS, step_num = dt / 0.008)
    end
    P->>S: servo_move_enable(false)
    P-->>M: 动作结果
```

图依据：JAKARobotics/jaka_ros2@f6b28c6，读过 README.md、jaka_ros2_documentation.md（login 相关段）、src/jaka_driver/launch/robot_start.launch.py、src/jaka_driver/src/jaka_driver.cpp（main、login/power_on/joint_move 回调、get_conn_scoket_state）、src/jaka_planner/src/moveit_server.cpp（main 与 goalCb）。libjakaAPI.so 为预编译库，内部未读。

## 关联页面

- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [机器人控制系统架构](../methods/robot-control-architecture.md)：了解指令、状态与执行器接口。
- [机器人软件系统集成](../methods/robot-software-integration.md)：对照通信、驱动与运行接口。

## 参考来源

- [jaka_ros2 源码归档](../../sources/repos/jaka_ros2.md)（<https://github.com/JAKARobotics/jaka_ros2>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)
- 本轮固定源码、核对范围与边界见上方原始归档。

## 推荐继续阅读

- [节卡机器人 官方组织](https://github.com/JAKARobotics)
