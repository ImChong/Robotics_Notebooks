---
type: entity
tags: [repo, china-embodied-opensource, open-source, project]
status: complete
updated: 2026-12-12
related:
  - ../methods/robot-control-architecture.md
  - ../tasks/humanoid-locomotion.md
  - ../overview/china-domestic-embodied-opensource-76-companies-technology-map.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/china-domestic-opensource-424-coverage.md
sources:
  - ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
  - ../../sources/repos/limxsdk-lowlevel.md
summary: "limxsdk-lowlevel 提供逐际动力多机型的主机接入、状态订阅和低层命令公开接口。"
institutions:
  - limx
original:
  - ../../sources/repos/limxsdk-lowlevel.md
---

# 逐际动力低层控制接口：limxsdk-lowlevel

## 一句话定义

limxsdk-lowlevel 提供逐际动力多机型的主机接入、状态订阅和低层命令公开接口。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| API | Application Programming Interface | 给外部程序提供的调用接口 |
| ROS | Robot Operating System | 常见机器人中间件；不假设本项目必然依赖 |
| DDS | Data Distribution Service | 消息中间件标准 |

## 为什么重要

同一组接口可供仿真和上板使用，但状态与命令契约仍要按具体机器人型号核对。

## 核心原理

公开人形测试通过 `init` 接入后，分别注册机器人状态、IMU、遥控和诊断回调；写入命令是另一调用，不在读取状态时自动发生。

## 源码运行时序图

以下为[固定提交](https://github.com/limxdynamics/limxsdk-lowlevel/tree/077022c29ed1f3f861d7df5d95b9ccc9cce5994a)中相关示例或公开接口的静态调用关系。

```mermaid
sequenceDiagram
    participant A as 上层程序
    participant B as 低层 SDK 接口
    participant C as 机器人状态通道
    A->>B: 初始化后注册状态回调
    B->>C: 订阅状态与诊断数据
    C-->>A: 由回调交给调用方
```

## 工程实践

先核对型号和消息字段，再分开做只读状态确认、仿真闭环和实机单项验收；不要把同系列不同底盘看成可直接替换。

## 局限与风险

- 公开 API、测试和二进制入口不是机器人内部控制器源码；静态排查也不能保证控制延迟或机身稳定性。
- 根目录 Apache-2.0，固件、SDK 二进制和模型依赖各自核许可范围。
- 本次只静态核对公开文档、许可和源码，未运行 SDK、连接硬件或验证调用时延。

## 关联页面

- [机器人运控软件架构](../methods/robot-control-architecture.md)
- [人形运动](../tasks/humanoid-locomotion.md)
- [国内具身智能开源全景](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)

## 参考来源

- [固定源码与一手核对范围](../../sources/repos/limxsdk-lowlevel.md)
- [官方项目仓库](https://github.com/limxdynamics/limxsdk-lowlevel)

## 推荐继续阅读

- [固定版本的主要入口](https://github.com/limxdynamics/limxsdk-lowlevel/blob/077022c29ed1f3f861d7df5d95b9ccc9cce5994a/examples/test_humanoid.cpp)
