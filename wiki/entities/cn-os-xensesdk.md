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
  - ../../sources/repos/xensesdk.md
summary: "xensesdk 按枚举读取本地或远端 Xense 传感器的图像、形变和推理输出，区分原始帧和估计量。"
institutions:
  - qianjue
original:
  - ../../sources/repos/xensesdk.md
---

# 千觉触觉传感器 Python API：xensesdk

## 一句话定义

xensesdk 按枚举读取本地或远端 Xense 传感器的图像、形变和推理输出，区分原始帧和估计量。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| API | Application Programming Interface | 给外部程序提供的调用接口 |
| ROS | Robot Operating System | 常见机器人中间件；不假设本项目必然依赖 |
| SDK | Software Development Kit | 设备接口与示例 |

## 为什么重要

多输出同读便于把触觉图像与其时间信息一起记录，但不能仅据此推出跨设备硬件同步或测力精度。

## 核心原理

本地基础示例用 `Sensor.create` 并关闭推理，随后以 `selectSensorInfo` 读取原始图、增强差分图及时间戳；远端基础示例以服务识别到的设备地址读取校正图。

## 源码运行时序图

以下为[固定提交](https://github.com/XenseRobotics/xensesdk/tree/d73909c23843f4e2429db21b7f0b362280248835)中相关示例或公开接口的静态调用关系。

```mermaid
sequenceDiagram
    participant A as 应用
    participant B as Sensor 接口
    participant C as 本地设备或远端服务
    A->>B: 根据接入方式构造传感器
    B->>C: 按枚举请求选定观测
    C-->>A: 返回相应图像和可选时间信息
```

## 工程实践

验收时分开记录本地原始图、远端帧和启用推理的输出；推理后端、CUDA/cuDNN 与各传感器版本要按官方文档核对。

## 局限与风险

- 仓内公开文档和示例不等于模型权重或推理内部均已核对，估计力场也不是量值溯源报告。
- 未见固定快照根目录独立许可证；PyPI 安装说明不能单独确定仓库与模型再分发条款。
- 本次只静态核对公开文档、许可和源码，未运行 SDK、连接硬件或验证调用时延。

## 关联页面

- [机器人传感器接入](../methods/robot-sensor-integration.md)
- [遥操作](../tasks/teleoperation.md)
- [国内具身智能开源全景](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)

## 参考来源

- [固定源码与一手核对范围](../../sources/repos/xensesdk.md)
- [官方项目仓库](https://github.com/XenseRobotics/xensesdk)

## 推荐继续阅读

- [固定版本的主要入口](https://github.com/XenseRobotics/xensesdk/blob/d73909c23843f4e2429db21b7f0b362280248835/Examples/example_remote_basic.py)
