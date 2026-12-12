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
  - ../../sources/repos/frcobot_ros2.md
summary: "用 ROS 2 服务暴露厂商指令，并提供不同控制器版本的硬件插件和 MoveIt 配置。"
institutions:
  - fair-innovation
original:
  - ../../sources/repos/frcobot_ros2.md
---

# FAIRINO frcobot_ros2｜法奥 ROS 2 驱动

## 一句话定义

用 ROS 2 服务暴露厂商指令，并提供不同控制器版本的硬件插件和 MoveIt 配置。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| ROS | Robot Operating System | 节点与服务运行环境 |
| RPC | Remote Procedure Call | 厂商命令调用 |
| SDK | Software Development Kit | 机器人底层接口 |

## 为什么重要

服务返回是指令处理结果；MoveIt 配置若用模拟硬件则没有实机反馈。

- 收录于 [国内具身智能开源全景（76 家 · 424 项）](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md) 的 **第五层** 分组。

## 核心原理

服务定义把命令串和返回串分开；具体命令由服务节点解析。硬件插件路径由控制器管理器另行调用，会读写机器人接口。 固定的 fairino10_v6 模型文件默认配置 mock_components/GenericSystem；这是模拟硬件接口，接实机需另用对应的硬件插件及其配置。

| 字段 | 内容 |
|------|------|
| 机构 | 法奥意威 |
| 类别 | 工程与工具 |
| 官方组织 | https://github.com/FAIR-INNOVATION |

## 工程实践

先锁定设备软件版本，核对选择的包、插件、假硬件与控制器接口，再分别验证命令服务与轨迹链。

固定 [源码快照](https://github.com/FAIR-INNOVATION/frcobot_ros2/tree/eb6d7ce40071aeb1a0c06e40e95f3be46bd7594e) 核对配置和公开接口，再进入仿真或实机验证。

## 局限与风险

多版本目录不能互换；预编译厂商库、正式控制器端实现和实机时延未审核。

许可：固定快照无根许可；所核对硬件包清单还是 TODO，不假定公开源码可以再分发。 本次仅静态核对。

## 关联页面

- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [机器人控制系统架构](../methods/robot-control-architecture.md)：了解指令、状态与执行器接口。
- [机器人软件系统集成](../methods/robot-software-integration.md)：对照通信、驱动与运行接口。

## 源码运行时序图

入口：`ros2 run <fairino_hardware_vX_Y_Z 包名> ros2_cmd_server`（各版本包名不同，如 v4_0_1 的 `project(fairino_hardware_v4_0_1)`；`CMakeLists.txt` 中 `add_executable(ros2_cmd_server ...)`，`src/command_server_node.cpp`）；ros2_control 路径则由 MoveIt/控制器管理器加载插件 `fairino_hardware/FairinoHardwareInterface`（`fairino_hardware.xml`）。下图以 `fairino_hardware_v4_0_1` 为例，各 `fairino_hardware_v*` 目录对应不同机器人软件版本。

```mermaid
sequenceDiagram
    participant U as ROS2 客户端（examples/srv_test_client 或 ros2 service call）
    participant N as command_server_node.cpp main()
    participant CS as robot_command_thread（command_server.cpp）
    participant CN as CNDE_recv_thread（CNDE_thread.cpp）
    participant SDK as libfairino FRRobot
    participant C as 法奥机器人控制器
    participant HW as FairinoHardwareInterface（fairino_hardware_interface.cpp）
    participant MI as MoveIt / ros2_control

    N->>CS: make_shared<robot_command_thread>("fr_command_server")
    N->>CN: make_shared<CNDE_recv_thread>("CNDE_thread")
    CS->>SDK: SetRobotRealtimeStateConfig；RPC(controller_ip)，失败按重试次数重连
    SDK->>C: 建立 XML-RPC 连接
    CS->>CS: create_service(RemoteCmdInterface)；publisher nonrt_state_data；10ms / 100ms 定时器
    CN->>C: UDP socket 接收 104 字节状态帧（recvfrom）
    U->>CS: RemoteCmdInterface.cmd_str，如 "MoveJ(JNT1,100)"
    CS->>CS: _parseROSCommandData_callback：正则解析函数名与参数，查 _fr_function_list
    CS->>SDK: 对应包装函数，如 MoveJ -> GetForwardKin / GetInverseKinExaxis -> _ptr_robot->MoveJ
    SDK->>C: 下发运动指令
    CS-->>U: Response.cmd_res（"0" 成功 / "-1" 失败）
    loop 10ms 定时器
        CS->>SDK: GetRobotRealTimeState
        CS-->>U: 发布 nonrt_state_data
    end
    MI->>HW: on_activate
    HW->>SDK: RPC(ip)；GetActualJointPosDegree 同步初始指令位置
    loop 控制周期
        MI->>HW: read -> GetActualJointPosDegree（度转弧度）
        MI->>HW: write -> ServoJ(关节指令，周期 0.008)
        HW->>SDK: ServoJ
        SDK->>C: 伺服指令
    end
```

图依据：FAIR-INNOVATION/frcobot_ros2@eb6d7ce，读过 `README.md`、`fairino_msgs/srv/RemoteCmdInterface.srv`、`fairino_hardware_master/CMakeLists.txt`、`fairino_hardware_master/src/command_server_node.cpp`、`fairino_hardware_master/src/fairino_hardware_interface.cpp`、`fairino_hardware_master/src/CNDE_thread.cpp`（接收部分）、`fairino_hardware_v4_0_1/src/command_server.cpp`（构造函数、`_parseROSCommandData_callback`、`MoveJ` 片段、状态回调片段）、`fairino_hardware_v4_0_1/src/fairino_hardware_interface.cpp`（grep 到的 RPC/ServoJ/GetActualJointPosDegree 调用）。`libfairino.so` 为预编译二进制，内部未读；`fairino_*_moveit2_config` 的 `ros2_control.xacro` 默认使用 `mock_components/GenericSystem`，接入真机插件需自行替换（仅读了 fairino10 一份配置）。

## 参考来源

- [frcobot_ros2 源码归档](../../sources/repos/frcobot_ros2.md)（<https://github.com/FAIR-INNOVATION/frcobot_ros2>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)
- 本轮固定源码、核对范围与边界见上方原始归档。

## 推荐继续阅读

- [法奥意威 官方组织](https://github.com/FAIR-INNOVATION)
