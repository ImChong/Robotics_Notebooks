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
  - ../../sources/repos/gforcesdkembedded.md
summary: "gForceSDKEmbedded 以 C API 将 gForceJoint 的串口桥接流解析成手势、四元数与原始肌电等数据。"
institutions:
  - ohand
original:
  - ../../sources/repos/gforcesdkembedded.md
---

# 嵌入式肌电腕带 SDK：gForceSDKEmbedded

## 一句话定义

gForceSDKEmbedded 以 C API 将 gForceJoint 的串口桥接流解析成手势、四元数与原始肌电等数据。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| API | Application Programming Interface | 给外部程序提供的调用接口 |
| ROS | Robot Operating System | 常见机器人中间件；不假设本项目必然依赖 |
| EMG | Electromyography | 肌电信号 |

## 为什么重要

单片机不必直接处理腕带蓝牙协议，但需要自己实现平台串口输入和计时边界。

## 核心原理

`gForceJoint` 将腕带 BLE 数据转发给 AVR 或 ARM UART；`GF_Init` 注册读字节与毫秒计时回调，`GF_GetGForceData` 从回调取数并解析为 `GF_Data`，另有四元数转换 API。

## 源码运行时序图

以下为[固定提交](https://github.com/oymotion/gForceSDKEmbedded/tree/74aeeda48039a029e0002ecf855f3a25198b359b)中相关示例或公开接口的静态调用关系。

```mermaid
sequenceDiagram
    participant A as 主程序
    participant B as gForceAdapterC
    participant C as 平台串口与计时回调
    A->>B: GF_Init 注册回调后请求数据
    B->>C: 读取字节并检查超时
    C-->>A: 适配器据此解析 GF_Data
```

## 工程实践

接入时先对照 UART 接口与板上毫秒时间来源；离线对比手势类别和原始载荷，不把二者当作同一通道。

## 局限与风险

- 源码只覆盖主机上的适配器，不证明腕带固件公开或不同传感器版本的包格式兼容。
- 未见固定快照根目录独立许可证；头文件有 OYMotion 版权声明，不能据此推断再分发权利。
- 本次只静态核对公开文档、许可和源码，未运行 SDK、连接硬件或验证调用时延。

## 关联页面

- [机器人传感器接入](../methods/robot-sensor-integration.md)
- [遥操作](../tasks/teleoperation.md)
- [国内具身智能开源全景](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)

## 参考来源

- [固定源码与一手核对范围](../../sources/repos/gforcesdkembedded.md)
- [官方项目仓库](https://github.com/oymotion/gForceSDKEmbedded)

## 推荐继续阅读

- [固定版本的主要入口](https://github.com/oymotion/gForceSDKEmbedded/blob/74aeeda48039a029e0002ecf855f3a25198b359b/gForceAdapterC.c)
