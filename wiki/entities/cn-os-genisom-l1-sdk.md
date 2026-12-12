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
  - ../../sources/repos/genisom_l1_sdk.md
summary: "为 L1 四足机器人提供 C++ 控制例程、网络角色和消息协议文档。"
institutions:
  - zsibot
original:
  - ../../sources/repos/genisom_l1_sdk.md
---

# Genisom L1 SDK｜灵足 L1 控制接口

## 一句话定义

为 L1 四足机器人提供 C++ 控制例程、网络角色和消息协议文档。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| SDK | Software Development Kit | 软件接口和开发示例 |
| API | Application Programming Interface | 主机程序调用接口 |
| UDP | User Datagram Protocol | 网络报文传输方式 |

## 为什么重要

连接、控制权与运动命令是不同状态；仅有网络响应不保证指令可执行。

- 收录于 [国内具身智能开源全景（76 家 · 424 项）](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md) 的 **第一层** 分组。

## 核心原理

sdk_control.cpp 创建 ROLE_SDK 的 ZsibotExecutor，读取终端输入并通过公开方法组织命令；协议文档区分遥控与 SDK 角色。

| 字段 | 内容 |
|------|------|
| 机构 | 智身科技 |
| 类别 | SDK/驱动 |
| 官方组织 | https://github.com/zsibot |

## 工程实践

固定设备型号和连接模式；优先核实遥控与 SDK 控制权交接及可读状态。

固定 [源码快照](https://github.com/zsibot/genisom_L1_sdk/tree/f7ccbf393e96f1205af8cce8070c5886f9641428) 核对配置和公开接口，再进入仿真或实机验证。

## 局限与风险

一份键盘例程不证明轮足与纯足硬件支持同一动作、不证明运动性能或控制器内部实现。

许可：根目录 MIT，机器人固件不在本次核对范围。 本次仅静态核对。

## 源码运行时序图

入口：`./build/sdk_control`（`example/sdk_control.cpp` 的 `main()`，SDK 模式；遥控模式对应 `remote_control.cpp`）。SDK 核心实现以预编译静态库 `lib/<arch>/libzsibot.a` 提供，仓库内无其源码。

```mermaid
sequenceDiagram
    participant U as main()（example/sdk_control.cpp）
    participant E as ZsibotExecutor（include/zsibot_sdk/zsibot_api.h）
    participant L as libzsibot.a（闭源预编译实现）
    participant R as 机器狗（UDP 192.168.234.1）
    U->>E: ZsibotExecutor(Role::ROLE_SDK)，默认 send 8081 / recv 8080
    E->>L: 构造 m_impl（Pimpl）
    loop 连接维持（protocol.md：每 50ms）
        L->>R: heartbeat JSON
    end
    U->>E: SetCmd(CMD_SDK_CONTROL_RIGHT)（先申请控制权）
    E->>L: 命令 {"type":"cmd","cmd":...}
    L->>R: UDP 发送
    loop 键盘循环 while(true) + kbhit()
        U->>E: SetRemote(joystick[4], button[14])（如 w/s/a/d）
        E->>L: {"type":"remote", joystick, button}
        L->>R: UDP 发送遥控量
    end
    R-->>L: dog_state / feedback / imu_info / leg_joint_info 等 UDP 回包
    U->>E: GetPower() / GetBatteryInfo() / GetRPY() / GetLegHipJoint()
    E-->>U: 返回 SDK 已接收的状态值
    U->>E: SetCmd(CMD_EMERGENCY_STOP)（按键 0，软急停）
```

图依据：genisom_L1_sdk@f7ccbf3，读过 README.md、example/sdk_control.cpp、example/remote_control.cpp、include/zsibot_sdk/zsibot_api.h、docs/protocol/protocol.md、example/CMakeLists.txt、CMakeLists.txt（头文件与示例为源码；SDK 内部收发线程实现未开源，仅知 protocol.md 描述的消息格式与线程划分）。

## 关联页面

- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [机器人控制系统架构](../methods/robot-control-architecture.md)：了解命令、状态与执行接口。
- [机器人软件系统集成](../methods/robot-software-integration.md)：对照 SDK、通信与驱动接入。

## 参考来源

- [genisom_L1_sdk 源码归档](../../sources/repos/genisom_l1_sdk.md)（<https://github.com/zsibot/genisom_L1_sdk>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)

- 本轮固定源码、核对范围与边界见上方原始归档。

## 推荐继续阅读

- [智身科技 官方组织](https://github.com/zsibot)
