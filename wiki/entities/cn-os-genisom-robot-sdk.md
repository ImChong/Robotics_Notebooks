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
  - ../../sources/repos/genisom_robot_sdk.md
summary: "以 SDKClient 提供机器人接入和异步状态回调；quick_start.cpp 是只读连接检查。"
institutions:
  - zsibot
original:
  - ../../sources/repos/genisom_robot_sdk.md
---

# Genisom Robot SDK｜灵足通用机器人接口

## 一句话定义

以 SDKClient 提供机器人接入和异步状态回调；quick_start.cpp 是只读连接检查。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| SDK | Software Development Kit | 软件接口和开发示例 |
| API | Application Programming Interface | 主机程序调用接口 |
| IP | Internet Protocol | 连接目标网络地址 |

## 为什么重要

Connect 成功与真正收到状态是不同事件，启动文档单列网络设置。

- 收录于 [国内具身智能开源全景（76 家 · 424 项）](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md) 的 **第一层** 分组。

## 核心原理

示例先注册 IDataCallback，再 Connect；连接成功后读取设备信息并在窗口内等待状态，未收到时报告警告。 示例通过 OnRobotStateData 回调检查首帧；代码设定最长 5 秒观察窗口，它不是网络实时性指标。

| 字段 | 内容 |
|------|------|
| 机构 | 智身科技 |
| 类别 | SDK/驱动 |
| 官方组织 | https://github.com/zsibot |

## 工程实践

先验证正确网络及回调触发，再判断是否要接入控制；示例没有发送控制命令。

固定 [源码快照](https://github.com/zsibot/genisom_robot_sdk/tree/e8f959a22a6e5714bc299a551b45e1c182ac05c7) 核对配置和公开接口，再进入仿真或实机验证。

## 局限与风险

本页核对客户端公开接口，未验证实机网络、后续型号覆盖或底层协议的闭环时延。

许可：固定快照根目录未找到许可，不由公开可见推断再分发授权。 本次仅静态核对。

## 源码运行时序图

入口：`./quick_start 192.168.234.1 8082`（`example/quick_start.cpp` 的 `main()`，只读示例，不改变机器人状态；交互控制入口为 `./control <ip> <port>`）。SDK 核心以预编译共享库 `lib/<arch>/librobot_sdk.so` 提供，仓库内无其源码。

```mermaid
sequenceDiagram
    participant M as main()（example/quick_start.cpp）
    participant C as SDKClient（include/robot_sdk/sdk_client.hpp）
    participant S as librobot_sdk.so（闭源预编译实现）
    participant R as 运动控制主机（UDP 8082）
    participant D as DataCallback（应用侧回调）
    M->>C: SDKClient(错误回调)
    M->>C: SetDataCallback(data_callback)
    M->>C: Connect(ip, port, true)
    C->>S: 建立连接（默认 UDP）
    S->>R: 连接请求
    R-->>S: 状态与设备信息
    M->>C: GetDeviceInfo() / Version() / ProtocolVersion() / SystemVersion()
    C-->>M: 打印 SDK 与机器人版本、序列号
    loop 最多 5 秒，每 100ms 检查（ReceivedState）
        R-->>S: 周期性状态数据（约 1 Hz）
        S-->>D: OnRobotStateData(RobotState)（SDK I/O 线程）
        D-->>M: 置位 received_state_ 标志
    end
    M->>C: Disconnect(true)
    C->>S: 断开
    M-->>M: 返回 EXIT_SUCCESS / EXIT_FAILURE
```

图依据：genisom_robot_sdk@e8f959a，读过 README.md、example/quick_start.cpp、include/robot_sdk/sdk_client.hpp（声明）、docs/en/sdk_network_en.md、docs/en/sdk_callback_en.md；回调线程与频率取自 sdk_callback_en.md，SDK 内部收发实现未开源，未运行代码。

## 关联页面

- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [机器人控制系统架构](../methods/robot-control-architecture.md)：了解指令、状态与执行器接口。
- [机器人软件系统集成](../methods/robot-software-integration.md)：对照 SDK、通信与驱动接入。

## 参考来源

- [genisom_robot_sdk 源码归档](../../sources/repos/genisom_robot_sdk.md)（<https://github.com/zsibot/genisom_robot_sdk>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)

- 本轮固定源码、核对范围与边界见上方原始归档。

## 推荐继续阅读

- [智身科技 官方组织](https://github.com/zsibot)
