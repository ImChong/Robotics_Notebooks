---
type: entity
tags: [tool, teleoperation, independent-maintainer]
status: complete
updated: 2026-12-07
project_id: unified-teleop-xr
code: https://github.com/LiBinZyu/unified-teleop-xr
original:
  - ../../sources/repos/unified-teleop-xr.md
sources:
  - ../../sources/repos/unified-teleop-xr.md
related:
  - ../tasks/teleoperation.md
  - ../methods/robot-software-integration.md
summary: "Unity/OpenXR 头显将追踪状态、位姿和输入通过 CycloneDDS 直发 ROS 2，机器人侧仍需标定、重定向和安全控制。"
---

# Unified Teleop XR（UTXR）｜XR 追踪数据直发 ROS 2

## 一句话定义

UTXR 是 Bingru Li 独立维护的 Unity 工具，把 Quest/PICO 追踪与交互输入转换为 ROS 2 消息，通过 CycloneDDS 直接送给接收端。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| XR | Extended Reality | 头显、手柄和手部跟踪等输入 |
| DDS | Data Distribution Service | 数据发现、可靠性与分发中间件 |
| QoS | Quality of Service | 按消息流选择可靠性、历史和持久性 |
| RMW | ROS Middleware | ROS 2 调用底层中间件的接口 |

## 为什么重要

头显输入可复用于遥操作、记录和仿真，无需写 ROS–TCP 桥。它只发布观测，不解末端逆运动学，不输出电机命令，也不替代机器人侧的安全闭环。

## 流程总览

```mermaid
flowchart LR
  A["Quest 或 PICO：OpenXR 跟踪"] --> B["Unity 数据源：状态与输入"]
  B --> C["发布路由：按模式选话题与消息类型"]
  C --> D["CycloneDDS：坐标变换及 QoS"]
  D --> E["ROS 2 订阅：验证话题、帧与有效位"]
  E --> F["自建重定向、控制与记录链路"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant UI as XRPublishingUIController
  participant R as XRInputDdsRouter
  participant S as XRPublishSession
  participant X as XR 数据源
  participant D as XRCycloneDdsTransport
  participant G as ROS 2 订阅端
  UI->>R: 开启 Data Publish 并调用 StartPublishing
  R->>S: 选择当前模式通道并 Start
  S->>X: Open 各通道所需数据源
  S->>D: Open 创建 DDS 写端
  loop Unity Update 达到发布周期
    R->>S: Publish 并传入时间戳
    S->>X: Refresh 后按通道读取有效样本
    S->>D: Write 有效样本
    D-->>G: 写出标准消息
  end
```

固定源码中的发布频率默认值为 60 Hz，不代表实测频率或端到端延迟。模式切换、回到后台或网卡失效会停止发布。

## 工程实践

- 官方示例用 `rmw_cyclonedds_cpp`，在可达网段先查 `ros2 topic list`，再看 `/xr/head/pose`。检查 DDS Domain、网卡、数据频率与订阅 QoS；看到话题不代表输入可用。
- 带 Header 的消息使用 `xr_tracking`，默认坐标为 X 前、Y 左、Z 上，位置是米。位姿、速度及关节数组默认 BestEffort / Volatile / KeepLast(1)，跟踪状态另走 Reliable / TransientLocal。
- 每只手 26 × 8 个 float32，依次含状态、位置和四元数；此数组没有消息时间戳。同步采集应另记接收时刻，不能把独立主题当作原子快照。
- 手柄和手部模式互斥，切换后需重新开启；全身追踪在预构建 APK 中关闭，需在 Unity 中配置构建、按设备验收。

## 局限与风险

Safeguard 是头显输入后处理，不是机器人安全认证；收端仍需使能、看门狗、限速与失联停机。项目自有代码 MIT，第三方包另行授权。Record3D 空间视频需其付费 Wi-Fi 功能。本次仅通过四项诊断接收协议 CPU 夹具，未安装 APK 或接真机。

## 关联页面

- [遥操作](../tasks/teleoperation.md)：区分输入测量、机器人意图和执行链路。
- [机器人软件集成](../methods/robot-software-integration.md)：把时间、QoS 与有效性纳入联调验收。
- [遥操作纵深路线](../../roadmap/depth-teleoperation.md)：选型时把 UTXR 当作输入层，而非完整遥操作栈。

## 参考来源

- [固定源码、发布与核对记录](../../sources/repos/unified-teleop-xr.md)

## 推荐继续阅读

- [固定版本的接收诊断器](https://github.com/LiBinZyu/unified-teleop-xr/tree/e09de9b4fe7fe60af566078cfd6b8b5b8a96658e/CycloneDDS/subscriber)
