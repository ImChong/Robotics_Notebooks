---
type: entity
tags: [repo, china-embodied-opensource, open-source, project]
status: complete
updated: 2026-12-12
related:
  - ../overview/china-domestic-embodied-opensource-76-companies-technology-map.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/china-domestic-opensource-424-coverage.md
project_id: cn-os-gloria-m-sdk
code: https://github.com/Synria-Robotics/Gloria-M-SDK
original:
  - ../../sources/repos/gloria-m-sdk.md
sources:
  - ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
  - ../../sources/repos/gloria-m-sdk.md
summary: "经串口转 CAN 连接 Gloria-M 夹爪，分开模式切换、运动发送、参数和状态读取。"
institutions:
  - xuanya
---

# Gloria-M-SDK：Gloria-M 串口转 CAN 夹爪 Python SDK

## 一句话定义

**[Gloria-M-SDK](https://github.com/Synria-Robotics/Gloria-M-SDK/tree/f034f2632461e988c94c40d747aac8e7564591c6)**：经串口转 CAN 连接 Gloria-M 夹爪，分开模式切换、运动发送、参数和状态读取。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SDK | Software Development Kit | 真机控制与状态读取接口 |
| RL | Reinforcement Learning | 强化学习训练与策略优化 |
| VLA | Vision-Language-Action | 视觉–语言–动作统一策略 |
| Sim2Real | Simulation to Real | 仿真策略迁移真机 |
| URDF | Unified Robot Description Format | 机器人描述与仿真资产 |

## 为什么重要

GloriaGripper 门面建好控制器和传输层。可从 [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md) 查其在公司工具链中的位置。

## 核心原理

GloriaGripper 门面建好控制器和传输层。PV 例程先切模式并使能，再按位置和速度发命令并轮询；关节反馈电机位置与基于模型估计的指端力不是同一个物理量。

```mermaid
flowchart LR
    I["PV 位置速度目标"] --> P["控制器与传输"] --> O["夹爪反馈与退出"]
```

## 工程实践

FakeCanAdapter 是内存测试替身，不模拟夹爪接触动力学。应区分 PV 动作示例与带基线曲线的 MIT 力估计示例；这里仅追 PV 调用和状态轮询。

## 局限与风险

PV 示例的 try/finally 显式失能，但 disconnect() 和上下文退出均不发送失能；不能把释放串口视为硬件保护。示例初始模式切换、使能和刷新发生在 try 之前。

这里是固定源码的阅读核对，未运行代码或连接机器人。固定提交根 LICENSE 为 MIT。

## 源码运行时序图

```mermaid
sequenceDiagram
    participant A as PV 示例
    participant B as 门面 API 与控制器
    participant C as 串口转 CAN 和电机
    A->>B: 打开上下文并连接
    A->>B: 切换 PV、使能并刷新
    B->>C: 下发位置速度指令并轮询
    C-->>B: 解析状态回执
    A->>B: 示例 finally 主动失能
    B->>C: 发失能；上下文出口只断开连接
```

图依据：[固定提交 f034f263](https://github.com/Synria-Robotics/Gloria-M-SDK/tree/f034f2632461e988c94c40d747aac8e7564591c6)。完整 README、根 LICENSE、PV 示例、门面、MotorAPI/MotionAPI、CanController 及串口转 CAN 层代码。

## 关联页面

- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [机器人操作](../tasks/manipulation.md)：了解物体抓取与操作任务。
- [机器人操作系统与末端执行器](../methods/robotic-manipulation-systems.md)：了解机械臂、末端与控制接口。

## 参考来源

- [Gloria-M-SDK 源码归档](../../sources/repos/gloria-m-sdk.md)（<https://github.com/Synria-Robotics/Gloria-M-SDK>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)
- [官方固定提交 f034f263](https://github.com/Synria-Robotics/Gloria-M-SDK/tree/f034f2632461e988c94c40d747aac8e7564591c6)

## 推荐继续阅读

- [玄雅科技 官方组织](https://github.com/Synria-Robotics)
