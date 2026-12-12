---
type: entity
tags: [repo, china-embodied-opensource, open-source, project]
status: complete
updated: 2026-12-12
related:
  - ../overview/china-domestic-embodied-opensource-76-companies-technology-map.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/china-domestic-opensource-424-coverage.md
project_id: cn-os-bessica-d-sdk
code: https://github.com/Synria-Robotics/Bessica-D-SDK
original:
  - ../../sources/repos/bessica-d-sdk.md
sources:
  - ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
  - ../../sources/repos/bessica-d-sdk.md
summary: "为 Bessica-D 提供双臂关节、夹爪和串口状态接口，可分别指定单臂或双臂目标。"
institutions:
  - xuanya
---

# Bessica-D-SDK：Bessica-D 双臂 Python SDK

## 一句话定义

**[Bessica-D-SDK](https://github.com/Synria-Robotics/Bessica-D-SDK/tree/bc908e1a3368a3c414152621875b0322f80dde4b)**：为 Bessica-D 提供双臂关节、夹爪和串口状态接口，可分别指定单臂或双臂目标。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SDK | Software Development Kit | 真机控制与状态读取接口 |
| RL | Reinforcement Learning | 强化学习训练与策略优化 |
| VLA | Vision-Language-Action | 视觉–语言–动作统一策略 |
| Sim2Real | Simulation to Real | 仿真策略迁移真机 |
| URDF | Unified Robot Description Format | 机器人描述与仿真资产 |

## 为什么重要

单臂目标是 7 个角度，双臂是 2×7；关节入口当前只接受度。可从 [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md) 查其在公司工具链中的位置。

## 核心原理

单臂目标是 7 个角度，双臂是 2×7；关节入口当前只接受度。API 的单臂分支把 left_arm / right_arm 交给驱动时互换标签，而 both 分支按数组行分发；不能凭调用名猜串口编号或物理左右。

```mermaid
flowchart LR
    I["单／双臂角度目标"] --> P["选臂和串口发送"] --> O["返回发送状态"]
```

## 工程实践

静态核对后应以设备标记及厂商手册单独确认左右映射，分别记录关节与夹爪反馈。例程两次单臂发送加固定 sleep 不是严格时间同步的双臂轨迹。

## 局限与风险

README 与例程注明 GPL v3.0，固定树未见根 LICENSE；下游应另核实际分发的条款。

这里是固定源码的阅读核对，未运行代码或连接机器人。没有验证任何移动或夹取结果。

## 源码运行时序图

```mermaid
sequenceDiagram
    participant A as Bessica-D 示例
    participant B as SynriaBRobotAPI 和 ServoDriver
    participant C as 串口与控制板
    A->>B: create_robot 后显式 connect
    A->>B: 发送单臂关节目标
    B->>B: 检查度单位，按 API 开关选择驱动臂标签
    B->>C: 发送关节命令
    C-->>B: 可供读取的状态反馈
    B-->>A: 默认不等待到位
    A->>B: finally 断开
```

图依据：[固定提交 bc908e1a](https://github.com/Synria-Robotics/Bessica-D-SDK/tree/bc908e1a3368a3c414152621875b0322f80dde4b)。完整 README、pyproject、关节例程、工厂／API、ServoDriver 的单／双臂目标函数、串口和状态解析路径。

## 关联页面

- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [机器人操作](../tasks/manipulation.md)：了解物体抓取与操作任务。
- [机器人操作系统与末端执行器](../methods/robotic-manipulation-systems.md)：了解机械臂、末端与控制接口。

## 参考来源

- [Bessica-D-SDK 源码归档](../../sources/repos/bessica-d-sdk.md)（<https://github.com/Synria-Robotics/Bessica-D-SDK>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)
- [官方固定提交 bc908e1a](https://github.com/Synria-Robotics/Bessica-D-SDK/tree/bc908e1a3368a3c414152621875b0322f80dde4b)

## 推荐继续阅读

- [玄雅科技 官方组织](https://github.com/Synria-Robotics)
