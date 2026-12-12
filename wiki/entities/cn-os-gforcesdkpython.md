---
type: entity
tags: [repo, china-embodied-opensource, project]
status: complete
updated: 2026-12-12
related:
  - ../methods/robot-sensor-integration.md
  - ../tasks/teleoperation.md
  - ../overview/china-domestic-embodied-opensource-76-companies-technology-map.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/china-domestic-opensource-424-coverage.md
sources:
  - ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
  - ../../sources/repos/gforcesdkpython.md
summary: "gForceSDKPython 是以 Bleak 承载异步 BLE I/O 的腕带 Python 接口，区分命令应答和传感数据通知。"
institutions:
  - ohand
original:
  - ../../sources/repos/gforcesdkpython.md
---

# 腕带 Bluetooth SDK：gForceSDKPython

## 一句话定义

gForceSDKPython 是以 Bleak 承载异步 BLE I/O 的腕带 Python 接口，区分命令应答和传感数据通知。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| API | Application Programming Interface | 给外部程序提供的调用接口 |
| ROS | Robot Operating System | 常见机器人中间件；不假设本项目必然依赖 |
| EMG | Electromyography | 肌电信号 |

## 为什么重要

读取录制流时需要分别处理设备连接、响应超时与数据回调，不可把扫描发现当成连续采样。

## 核心原理

`GForceProfile` 在连接后订阅命令特征的响应；`startDataNotification` 订阅独立的数据特征并转交事件处理，`stopDataNotification` 可移除通知。

## 源码运行时序图

以下为[固定提交](https://github.com/oymotion/gForceSDKPython/tree/f20dc45a7e869588b69497f393a50734c213530c)中相关示例或公开接口的静态调用关系。

```mermaid
sequenceDiagram
    participant A as 异步调用端
    participant B as GForceProfile
    participant C as Bleak 设备连接
    A->>B: 建立连接并请求数据通知
    B->>C: 分别注册命令响应和数据通知处理
    C-->>A: 数据特征的事件交给 SDK 回调
```

## 工程实践

核查实际设备的 BLE 后端、通知类型和事件循环；以离线样本验证解析，把丢帧与断开分别记账。

## 局限与风险

- README 声称可用于 Windows 和 Linux，但没有实测覆盖矩阵；不把此接口和使用 bluepy 的旧 ROS 包视为同一实现。
- 未见固定快照根目录独立许可证，公开可读不等于允许再分发。
- 本次只静态核对公开文档、许可和源码，未运行 SDK、连接硬件或验证调用时延。

## 关联页面

- [机器人传感器接入](../methods/robot-sensor-integration.md)
- [遥操作](../tasks/teleoperation.md)
- [国内具身智能开源全景](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)

## 参考来源

- [固定源码与一手核对范围](../../sources/repos/gforcesdkpython.md)
- [官方项目仓库](https://github.com/oymotion/gForceSDKPython)

## 推荐继续阅读

- [固定版本的主要入口](https://github.com/oymotion/gForceSDKPython/blob/f20dc45a7e869588b69497f393a50734c213530c/gforce.py)
