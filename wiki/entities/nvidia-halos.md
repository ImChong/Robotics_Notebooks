---
type: entity
title: "NVIDIA Halos｜物理 AI 全栈安全平台"
project_id: nvidia-halos
project: https://www.nvidia.com/en-us/ai-trust-center/halos/
code: https://github.com/NVIDIA/halos-outside-in-safety
tags: [nvidia, robotics, physical-ai, safety, simulation, humanoid, industrial-automation]
status: complete
updated: 2026-12-08
original:
  - ../../sources/sites/nvidia-halos-for-robotics.md
  - ../../sources/repos/nvidia-halos-outside-in-safety.md
related:
  - ./agility-robotics.md
  - ./holoscan-sensor-bridge.md
  - ./isaac-sim.md
  - ../concepts/hardware-in-the-loop.md
  - ../concepts/robot-safety-state-machine.md
  - ../methods/robot-simulation-integration.md
  - ../tasks/loco-manipulation.md
sources:
  - ../../sources/sites/nvidia-halos-for-robotics.md
  - ../../sources/repos/nvidia-halos-outside-in-safety.md
summary: "NVIDIA Halos 是自动驾驶与机器人共用的全栈安全体系。机器人版将 IGX Thor、Halos OS、安全应用、仿真验证和系统检查结合；公开 Outside-In 蓝图用于原型验证，不等于生产安全功能或整机认证。"
---

# NVIDIA Halos｜物理 AI 全栈安全平台

## 一句话定义

NVIDIA Halos 把计算平台、安全基础软件、应用与系统检查放在同一架构内；2026 年 6 月发布的 Halos for Robotics 将这套做法扩展到工业机器人、人形机器人和自主移动机器人。它不是单一感知模型或机器人控制策略。

## 英文缩写速查

| 缩写 | 含义 | 本文语境 |
|---|---|---|
| FSI | Functional Safety Island | IGX Thor 的硬件功能安全岛 |
| ATL | Automated Trailer Loading | 蓝图的自动装车参考场景 |
| SIL | Software-in-the-Loop | 软件在环，不是功能安全等级 |
| HIL | Hardware-in-the-Loop | 硬件在环，闭环刺激仍来自仿真 |
| VSS | Video Search and Summarization | 蓝图选用的参考感知后端 |

## 为什么重要

对仓储[移动操作](../tasks/loco-manipulation.md)而言，策略会完成任务，不表示人员突然进入盲区时仍能安全工作。Halos 的工程价值在于让感知、决策和验证各有明确接口，便于单独检查失效。可结合[机器人安全状态机](../concepts/robot-safety-state-machine.md)理解功能边界，再用[机器人仿真集成](../methods/robot-simulation-integration.md)组织接口联调。

## 核心机制

| 层 | 机器人版 | 边界 |
|---|---|---|
| 平台 | IGX Thor / FSI、[Holoscan Sensor Bridge](./holoscan-sensor-bridge.md) | 计算及传感器接入基础，不代表工位获证 |
| 软件 | Halos OS / Halos Core | 提供安全应用运行的基础；Core 公开入口是注册开发者早期访问 |
| 应用 | Outside-In 蓝图 | 用场地固定相机补足机载视野；机载感知属于 Inside-Out，不是同一套参考实现 |
| 验证与检查 | SIL/HIL、Halos AI Systems Inspection Lab | 测试证据与检查报告可用于认证流程，不替代产品或系统认证 |

```mermaid
flowchart LR
  A["机载或场地传感器"] --> B["IGX Thor 与传感器接入"]
  B --> C["Halos OS / Halos Core"]
  C --> D["安全应用与设备接口"]
  D --> E["仿真验证与集成证据"]
  E --> F["Halos 实验室检查"]
  F --> G["第三方系统认证流程"]
```

### 源码运行时序图（Outside-In 蓝图闭环）

参考装车工位中，固定相机画面先经 VSS 感知处理；应用层 Safety Core 对结构化事件做融合并调用场景决策器。下图区分两个公开源码路径：ATL 整数决策用于显示与评分，仿真叉车不以它改变运动；启用 Proximity 配置时，叉车控制器会用收到的邻近决策约束速度。两条路径都不代表 Halos Core 内部或 Digit 的私有运行时。

```mermaid
sequenceDiagram
  participant I as Isaac Sim 场景
  participant V as VSS 感知
  participant E as Safety Core 事件整合
  participant D as 场景决策器
  participant B as 通信层与 ROS 2 桥接
  participant F as 仿真叉车控制器
  I->>V: 模拟场地相机画面
  V->>E: 结构化感知事件
  E->>D: 汇总事件及状态
  alt ATL 参考决策
    D->>B: 发布 ATL 决策
    B-->>I: 可视化状态，不作为驱动指令
  else Proximity 邻近控制启用
    D->>B: 发布邻近决策
    B->>F: 发送配对邻近决策
    F->>I: 应用仿真速度限制
  end
```

## 工程实践

- **先选测试范围。** `base` 在现成事件流上查看决策，不运行仿真闭环。SIL 在单机运行感知、安全应用和 [Isaac Sim](./isaac-sim.md)，适合先验证遮挡与事件传递。用 [HIL](../concepts/hardware-in-the-loop.md) 才能把部分组件换到目标 IGX Thor；叉车仍是模拟设备。
- **记录配置与边界。** 固定蓝图、感知后端、仿真场景和硬件版本；官方说明 IGX Thor 配置仍涉及 1.3 版本，不能把 1.4.0 文档的全部能力默认套在 HIL 上。蓝图 Apache-2.0，不代表依赖容器匿名可拉取。
- **区分厂商案例。** [Agility Robotics](./agility-robotics.md) 公告的是 Digit 5 集成 IGX Thor 和 Halos 到自家人员检测系统，不是用仓库叉车示例直接控制人形，也未借此公告整机获证。

## 常见误区与局限

- ANAB 认可的是检查机构和适用范围；整机认证取决于具体配置和证据。蓝图自带安全声明，明确只用于原型、评估与集成开发，不能替代现实现场的独立认证安全系统。
- 参考控制主要按单叉车设计，多叉车是实验性场景。SIL/HIL 通过不等于验证真机的停止距离、遮挡下漏检或整个工位的风险。
- 本页核对官方文本和源码；未运行 GPU 仿真、目标硬件或真机，没有独立性能或认证结论。

## 关联页面

- [机器人安全状态机](../concepts/robot-safety-state-machine.md) · [硬件在环](../concepts/hardware-in-the-loop.md) · [机器人仿真集成](../methods/robot-simulation-integration.md)
- [Agility Robotics](./agility-robotics.md) · [Holoscan Sensor Bridge](./holoscan-sensor-bridge.md) · [移动操作](../tasks/loco-manipulation.md)

## 参考来源

- [NVIDIA Halos 机器人版：官方入口及认证材料](../../sources/sites/nvidia-halos-for-robotics.md)
- [Outside-In：官方白皮书与固定源码快照](../../sources/repos/nvidia-halos-outside-in-safety.md)

## 继续阅读

- [Outside-In 快速入门](https://docs.nvidia.com/halos/outside-in-safety/getting-started) · [已知限制](https://docs.nvidia.com/halos/outside-in-safety/known-limitations)
- [ANAB 检查机构认可范围](https://anab.ansi.org/anab-expands-nvidias-scope/)
