---
type: entity
tags: [repo, china-embodied-opensource, open-source, project]
status: complete
updated: 2026-12-12
related:
  - ../methods/robotic-manipulation-systems.md
  - ../tasks/manipulation.md
  - ../overview/china-domestic-embodied-opensource-76-companies-technology-map.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/china-domestic-opensource-424-coverage.md
sources:
  - ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
  - ../../sources/repos/xarm-python-sdk.md
summary: "xArm-Python-SDK 提供 xArm、UFACTORY 850 和 Lite6 的 Python 封装，统一连接、设备状态和运动接口。"
institutions:
  - zhongwei
original:
  - ../../sources/repos/xarm-python-sdk.md
---

# UFACTORY Python API：xArm-Python-SDK

## 一句话定义

xArm-Python-SDK 提供 xArm、UFACTORY 850 和 Lite6 的 Python 封装，统一连接、设备状态和运动接口。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| API | Application Programming Interface | 给外部程序提供的调用接口 |
| ROS | Robot Operating System | 常见机器人中间件；不假设本项目必然依赖 |
| SDK | Software Development Kit | 设备接口与示例 |

## 为什么重要

用属性和错误码来区分连接、控制器状态与运动请求，不必从机械臂驱动重新推导上位机协议。

## 核心原理

`XArmAPI` 封装内部机械臂对象；公开属性包括 `connected`、`default_is_radian`、`state`、`error_code` 和位置。示例 `0002-get_property.py` 先启用运动并设模式、状态，再读取属性。

## 源码运行时序图

以下为[固定提交](https://github.com/xArm-Developer/xArm-Python-SDK/tree/68279fbd6b2cc612f01975981a6c4632a31a6002)中相关示例或公开接口的静态调用关系。

```mermaid
sequenceDiagram
    participant A as 调用方
    participant B as XArmAPI
    participant C as 内部机械臂对象
    A->>B: 构造客户端并查询公开属性
    B->>C: 读取内部报告与机械臂属性
    C-->>A: 返回状态和错误码
```

## 工程实践

按实机控制器版本核查 API 兼容表，先隔离核对单位和可见状态；不要把这个示例当作无副作用的连通性探测。

## 局限与风险

- 固件权限、单位、设备状态与连接成功是不同问题。示例执行 `motion_enable`，不宜直接对运行中的并联设备照搬。
- 根目录许可为 UFACTORY BSD 3-Clause 文本；固件不在该许可核查范围。
- 本次只静态核对公开文档、许可和源码，未运行 SDK、连接硬件或验证调用时延。

## 关联页面

- [机器人操作系统](../methods/robotic-manipulation-systems.md)
- [机器人操作](../tasks/manipulation.md)
- [国内具身智能开源全景](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)

## 参考来源

- [固定源码与一手核对范围](../../sources/repos/xarm-python-sdk.md)
- [官方项目仓库](https://github.com/xArm-Developer/xArm-Python-SDK)

## 推荐继续阅读

- [固定版本的主要入口](https://github.com/xArm-Developer/xArm-Python-SDK/blob/68279fbd6b2cc612f01975981a6c4632a31a6002/xarm/wrapper/xarm_api.py)
