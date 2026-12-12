---
type: entity
tags: [repo, china-embodied-opensource, open-source, project]
status: complete
updated: 2026-12-12
related:
  - ../overview/china-domestic-embodied-opensource-76-companies-technology-map.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/china-domestic-opensource-424-coverage.md
project_id: cn-os-alicia-m-sdk
code: https://github.com/Synria-Robotics/Alicia-M-SDK
original:
  - ../../sources/repos/alicia-m-sdk.md
sources:
  - ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
  - ../../sources/repos/alicia-m-sdk.md
summary: "将 Alicia-M 的连接、PV 位置速度控制和 MIT 关节参数控制封装为 Python API。"
institutions:
  - xuanya
---

# Alicia-M-SDK：Alicia-M 机械臂模式管理与执行 SDK

## 一句话定义

**[Alicia-M-SDK](https://github.com/Synria-Robotics/Alicia-M-SDK/tree/52dc617774a856fffa004cbf90f430e08f06ef29)**：将 Alicia-M 的连接、PV 位置速度控制和 MIT 关节参数控制封装为 Python API。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SDK | Software Development Kit | 真机控制与状态读取接口 |
| RL | Reinforcement Learning | 强化学习训练与策略优化 |
| VLA | Vision-Language-Action | 视觉–语言–动作统一策略 |
| Sim2Real | Simulation to Real | 仿真策略迁移真机 |
| URDF | Unified Robot Description Format | 机器人描述与仿真资产 |

## 为什么重要

创建对象后读取设备模式，关节 API 按当前模式分派 move_pv 或 move_mit。可从 [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md) 查其在公司工具链中的位置。

## 核心原理

创建对象后读取设备模式，关节 API 按当前模式分派 move_pv 或 move_mit。位置目标用度作为输入时先转弧度；PV 路径由 JointController 调用设备层发送帧。

```mermaid
flowchart LR
    I["模式与目标关节角"] --> P["PV 模式分派与发送"] --> O["反馈与退出"]
```

## 工程实践

PV 关节示例发现当前非 PV 时要求用户确认再切换。示例的位置、速度与等待策略只对应这一入口，其他接口可选力矩相关参数。

## 局限与风险

设备连接和切换模式需区分，后者不是每次发关节命令的必做步骤；示例中显式提示切换期间可能短暂失能。

这里是固定源码的阅读核对，未运行代码或连接机器人。固定提交根 LICENSE 为 MIT。

## 源码运行时序图

```mermaid
sequenceDiagram
    participant A as Alicia-M PV 示例
    participant B as API 和 JointController
    participant C as 设备和串口
    A->>B: 建立连接并读取当前控制模式
    A->>B: 非 PV 时经用户确认才请求切换
    A->>B: 提交目标及单位速度
    B->>B: 按当前模式分派 move_pv
    B->>C: send_pv 由设备层封包
    C-->>B: 提供关节反馈
    B-->>A: 阻塞等待路径返回
    A->>B: finally 断连
```

图依据：[固定提交 52dc6177](https://github.com/Synria-Robotics/Alicia-M-SDK/tree/52dc617774a856fffa004cbf90f430e08f06ef29)。完整 README、根 LICENSE、关节 PV 示例、入口／门面、JointController 的模式与 move_pv、设备 PV 封包和连接接口。

## 关联页面

- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [机器人操作](../tasks/manipulation.md)：了解物体抓取与操作任务。
- [机器人操作系统与末端执行器](../methods/robotic-manipulation-systems.md)：了解机械臂、末端与控制接口。

## 参考来源

- [Alicia-M-SDK 源码归档](../../sources/repos/alicia-m-sdk.md)（<https://github.com/Synria-Robotics/Alicia-M-SDK>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)
- [官方固定提交 52dc6177](https://github.com/Synria-Robotics/Alicia-M-SDK/tree/52dc617774a856fffa004cbf90f430e08f06ef29)

## 推荐继续阅读

- [玄雅科技 官方组织](https://github.com/Synria-Robotics)
