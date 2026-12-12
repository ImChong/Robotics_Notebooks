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
  - ../../sources/repos/booster_robotics_sdk.md
  - ../../sources/repos/booster_robotics_sdk_ros2.md
summary: "给 B1 平台提供高层运动 RPC 和低层通信示例的控制 SDK。"
institutions:
  - booster
original:
  - ../../sources/repos/booster_robotics_sdk.md
---

# Booster Robotics SDK｜加速进化机器人接口

## 一句话定义

给 B1 平台提供高层运动 RPC 和低层通信示例的控制 SDK。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| SDK | Software Development Kit | 机器人开发包 |
| RPC | Remote Procedure Call | 调用高层服务 |
| DDS | Data Distribution Service | 低层及状态消息中间件 |

## 为什么重要

高层动作请求与低层电机消息是不同接口，不能把速度指令解释成指定关节力矩。

- 收录于 [国内具身智能开源全景（76 家 · 424 项）](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md) 的 **第一层** 分组。

## 核心原理

高层示例经 B1LocoClient 将请求交给 SDK，低层消息收发不走相同调用契约。 高层示例的首个参数是网络接口名，供 ChannelFactory 初始化；不是机器人 IP。B1LocoClient 的返回码不代表外部测量已确认机器人到达目标。

| 字段 | 内容 |
|------|------|
| 机构 | 加速进化 |
| 类别 | SDK/驱动 |
| 官方组织 | https://github.com/BoosterRobotics |

## 工程实践

核对所用机型、控制模式、系统架构和示例权限；ROS 2 封装另行管理。

固定 [源码快照](https://github.com/BoosterRobotics/booster_robotics_sdk/tree/87a9a26d06a94ddd50968e7576f1170f6fa5a80f) 核对配置和公开接口，再进入仿真或实机验证。

## 局限与风险

预编译 SDK 库和机器人控制器不在本次源码核对范围；不据示例推断固件实现或时延。

许可：根目录 Apache-2.0 声明；预编译库未审计。 本次仅静态核对。

## 源码运行时序图

入口：`cd build && cmake .. && make` 后运行示例，如 `./b1_loco_example_client <network-interface>`（高层运动 RPC）、`./b1_low_level_subscriber`、`./b1_low_level_publisher`（低层 DDS 话题）。本仓库提供头文件、示例源码与预编译静态库 `lib/<arch>/libbooster_robotics_sdk.a`；库内部实现（RPC 与 DDS 传输）为二进制，下图只画示例与头文件中可见的调用，库内部不展开。

```mermaid
sequenceDiagram
    participant EX1 as example/high_level/b1_loco_example_client.cpp
    participant CF as ChannelFactory (channel/channel_factory.hpp)
    participant LC as B1LocoClient (b1/b1_loco_client.hpp)
    participant SVC as 机器人端运动服务（rt/LocoApiTopic）
    participant EX2 as example/low_level/low_level_subscriber.cpp
    participant EX3 as example/low_level/low_level_publisher.cpp
    participant BUS as DDS 话题 rt/low_state、rt/joint_ctrl

    EX1->>CF: ChannelFactory::Instance()->Init(0, argv[1])
    EX1->>LC: client.Init() 绑定 rt/LocoApiTopic
    loop 读标准输入命令
        EX1->>LC: ChangeMode(kPrepare/kDamping/kWalking/kCustom)
        LC->>SVC: SendApiRequest(kChangeMode, JSON)
        SVC-->>LC: 状态码
        EX1->>LC: Move(vx, vy, vyaw) / RotateHead / ControlDexterousHand
        LC->>SVC: SendApiRequest(kMove 等, JSON)
        SVC-->>LC: 状态码（0 为成功）
    end
    Note over EX2,BUS: 低层：均先 ChannelFactory::Instance()->Init(0)
    EX2->>BUS: ChannelSubscriber<LowState>("rt/low_state", Handler).InitChannel()
    BUS-->>EX2: Handler 打印 IMU 与电机状态
    EX3->>BUS: ChannelPublisher<LowCmd>(kTopicJointCtrl).InitChannel()
    loop 周期发布
        EX3->>BUS: 填 MotorCmd（q/dq/tau/kp/kd/weight）后 Write(&low_cmd)
    end
```

图依据：BoosterRobotics/booster_robotics_sdk@87a9a26，读过 `README.md`、`CMakeLists.txt`、`example/high_level/b1_loco_example_client.cpp`、`example/low_level/{low_level_subscriber,low_level_publisher}.cpp`、`include/booster/robot/b1/{b1_loco_client,b1_api_const}.hpp`、`include/booster/robot/rpc/rpc_client.hpp`。预编译库内部（RPC 与 DDS 实现）无源码可读，未画；机器人端服务一侧同样不在本仓库内。

## 关联页面

- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [机器人控制系统架构](../methods/robot-control-architecture.md)：了解指令、状态与执行器接口。
- [机器人软件系统集成](../methods/robot-software-integration.md)：对照 SDK、通信与驱动接入。

## 参考来源

- [booster_robotics_sdk_ros2 源码归档](../../sources/repos/booster_robotics_sdk_ros2.md)（<https://github.com/BoosterRobotics/booster_robotics_sdk_ros2>）

- [booster_robotics_sdk 源码归档](../../sources/repos/booster_robotics_sdk.md)（<https://github.com/BoosterRobotics/booster_robotics_sdk>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)
- 本轮固定源码、核对范围与边界见上方原始归档。

## 推荐继续阅读

- [加速进化 官方组织](https://github.com/BoosterRobotics)
