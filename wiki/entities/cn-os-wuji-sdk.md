---
type: entity
tags: [repo, china-embodied-opensource, open-source, project]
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
  - ../../sources/repos/wuji-sdk.md
summary: "wuji-sdk 提供 Python 和 C 接入，区分 Wuji 设备发现、连接与传感流订阅。"
institutions:
  - wuji-robotics
original:
  - ../../sources/repos/wuji-sdk.md
---

# 舞肌设备接入与订阅：wuji-sdk

## 一句话定义

wuji-sdk 提供 Python 和 C 接入，区分 Wuji 设备发现、连接与传感流订阅。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| API | Application Programming Interface | 给外部程序提供的调用接口 |
| ROS | Robot Operating System | 常见机器人中间件；不假设本项目必然依赖 |
| SDK | Software Development Kit | 设备接口与示例 |

## 为什么重要

发现设备、握手连通和持续精确采集是三个验证环节；回调名称不是数据对齐结果。

## 核心原理

C 示例先 `wuji_init`，连接示例调用 `wuji_scan_devices`，再建立连接并读取设备信息；手套订阅示例为触觉、关节角、骨架和惯性各注册回调。

## 源码运行时序图

以下为[固定提交](https://github.com/wuji-technology/wuji-sdk/tree/9bf6936f18f8504954fd260935042170981843da)中相关示例或公开接口的静态调用关系。

```mermaid
sequenceDiagram
    participant A as 应用
    participant B as Wuji C 接口
    participant C as Glove 设备
    A->>B: 初始化后扫描并连接
    B->>C: 读取设备信息或订阅指定流
    C-->>A: 将数据递交应用回调
```

## 工程实践

核对设备代次、接口和时间基；实际记录前先在可控环境检查连通性以及回调停止、掉线和资源释放。

## 局限与风险

- C 头文件与公开示例不证明全部传输实现、固件或二进制内容已审计，也不能用示例当作频率测量。
- 根目录 MIT；由此不推断设备固件或第三方模型的再分发条款。
- 本次只静态核对公开文档、许可和源码，未运行 SDK、连接硬件或验证调用时延。

## 关联页面

- [机器人传感器接入](../methods/robot-sensor-integration.md)
- [遥操作](../tasks/teleoperation.md)
- [国内具身智能开源全景](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)

## 参考来源

- [固定源码与一手核对范围](../../sources/repos/wuji-sdk.md)
- [官方项目仓库](https://github.com/wuji-technology/wuji-sdk)

## 推荐继续阅读

- [固定版本的主要入口](https://github.com/wuji-technology/wuji-sdk/blob/9bf6936f18f8504954fd260935042170981843da/examples/c/wuji_glove/1_subscribe_callback.c)
