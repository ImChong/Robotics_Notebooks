---
type: entity
tags: [repo, china-embodied-opensource, open-source, project]
status: complete
updated: 2026-12-12
related:
  - ../overview/china-domestic-embodied-opensource-76-companies-technology-map.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/china-domestic-opensource-424-coverage.md
project_id: cn-os-alicia-d-sdk
code: https://github.com/Synria-Robotics/Alicia-D-SDK
original:
  - ../../sources/repos/alicia-d-sdk.md
sources:
  - ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
  - ../../sources/repos/alicia-d-sdk.md
summary: "从 Python 直接访问 Alicia-D 串口硬件，通过统一关节与夹爪接口发目标并读取反馈。"
institutions:
  - xuanya
---

# Alicia-D-SDK：Alicia-D 六轴机械臂 Python SDK

## 一句话定义

**[Alicia-D-SDK](https://github.com/Synria-Robotics/Alicia-D-SDK/tree/7c49e07b8fae73fc4ec02d8ba2dd15e27c429a28)**：从 Python 直接访问 Alicia-D 串口硬件，通过统一关节与夹爪接口发目标并读取反馈。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SDK | Software Development Kit | 真机控制与状态读取接口 |
| RL | Reinforcement Learning | 强化学习训练与策略优化 |
| VLA | Vision-Language-Action | 视觉–语言–动作统一策略 |
| Sim2Real | Simulation to Real | 仿真策略迁移真机 |
| URDF | Unified Robot Description Format | 机器人描述与仿真资产 |

## 为什么重要

联合目标 API 转为内部单位并提交给 ServoDriver。可从 [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md) 查其在公司工具链中的位置。

## 核心原理

联合目标 API 转为内部单位并提交给 ServoDriver。单独设置夹爪时同一命令仍需关节目标，优先复用缓存，也会尝试读当前位置；两者均不可用时该快照会退回六个零值。

```mermaid
flowchart LR
    I["关节角与夹爪目标"] --> P["单位转换与帧封装"] --> O["状态读取与等待"]
```

## 工程实践

核对关节角单位与 speed_deg_s。示例使用 set_robot_state 的等待分支，回查关节反馈接近目标；传输成功、反馈到位与任务执行成功不要混为一谈。

## 局限与风险

位置等待不等于接触确认；未验证不同固件版本返回行为。RoboCore 提供运动学／规划工具，图中的关节示例不依赖端到端视觉策略。

这里是固定源码的阅读核对，未运行代码或连接机器人。固定提交根 LICENSE 为 MIT。

## 源码运行时序图

```mermaid
sequenceDiagram
    participant A as Python 关节控制示例
    participant B as SynriaRobotAPI 和 ServoDriver
    participant C as 串口与设备
    A->>B: create_robot 自动连接
    A->>B: set_robot_state 提交关节度数
    B->>B: 度转弧度并更新关节缓存
    B->>C: 构建并发送联合目标帧
    C-->>B: 读取并解析关节反馈
    B-->>A: 等待分支返回是否到位
    A->>B: finally 断开
```

图依据：[固定提交 7c49e07b](https://github.com/Synria-Robotics/Alicia-D-SDK/tree/7c49e07b8fae73fc4ec02d8ba2dd15e27c429a28)。完整 README、根 LICENSE、pyproject、create_robot、关节示例、联合目标函数与串口收发／状态解析相关代码。

## 关联页面

- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [机器人操作](../tasks/manipulation.md)：了解物体抓取与操作任务。
- [机器人操作系统与末端执行器](../methods/robotic-manipulation-systems.md)：了解机械臂、末端与控制接口。

## 参考来源

- [Alicia-D-SDK 源码归档](../../sources/repos/alicia-d-sdk.md)（<https://github.com/Synria-Robotics/Alicia-D-SDK>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)
- [官方固定提交 7c49e07b](https://github.com/Synria-Robotics/Alicia-D-SDK/tree/7c49e07b8fae73fc4ec02d8ba2dd15e27c429a28)

## 推荐继续阅读

- [玄雅科技 官方组织](https://github.com/Synria-Robotics)
