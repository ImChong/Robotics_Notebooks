---
type: entity
tags: [curated-index, physical-ai, awesome-physical-ai, resource]
status: complete
updated: 2026-09-20
summary: "ROS 2 client stack for microcontrollers and embedded real-time robot components."
related:
  - ../entities/awesome-physical-ai-natnew.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../methods/vla.md
  - ../concepts/sim2real.md
sources:
  - ../../sources/repos/pai_awesome_resource_262_micro-ros.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
original: ../../sources/repos/pai_awesome_resource_262_micro-ros.md
---

# micro-ROS

**micro-ROS** 收录于 awesome-physical-ai（natnew）**第 262/384** 条，分组 **Production Patterns / Reference Architectures**。本页是 **清单索引**：给出它在清单中的位置与官方入口，细节以官方文档 / 原文为准。

## 一句话定义

ROS 2 client stack for microcontrollers and embedded real-time robot components.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| PAI | Physical AI | 具身/物理智能策展主题 |
| VLA | Vision-Language-Action | 资源条目常见落点 |
| Sim2Real | Simulation to Real | 部署与迁移对照 |

## 为什么重要

- ROS 2 client stack for microcontrollers and embedded real-time robot components.
- 想横向对照同一分组的其他工作，可以从 [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md) 逐条展开。
- 两份清单合并去重：同一条目只有这一页，出处见下方「参考来源」。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 262/384 |
| 分组 | Production Patterns / Reference Architectures |
| 来源清单 | natnew |
| 主链接 | <https://micro.ros.org/> |

## 核心原理

ROS 2 client stack for microcontrollers and embedded real-time robot components.

该条目在 Physical AI 清单中的角色是 **resource**，分组 **Production Patterns / Reference Architectures**。本页只给出清单里的问题设定与入口链接，不转载外部营销页或课程大纲。

这一页的用处是从清单跳到可核对的官方入口；机制细节、API 与版本以官方文档为准。

## 工程实践

| 字段 | 内容 |
|------|------|
| 官方入口 | <https://micro.ros.org/> |
| 开源核查 | 归档源自策展清单 `natnew/awesome-physical-ai @ 57063b6`；面向微控制器的 ROS 2 开源中间件生态门户 |

使用前先确认链接指向的是官方仓 / 文档，而不是镜像或过期 fork。

## 源码运行时序图

不适用：本页为 `awesome-physical-ai` 清单中指向 micro-ROS 官网生态门户的条目索引，未在本条目直接绑定单一代码仓库与运行入口。

## 局限与风险

- 不要把 Awesome 摘要当成完整方法证明或合规结论。
- 同名 GitHub 仓（natnew vs aichr）条目链接可能不同；以本页主链接与技术地图为准。
- 清单中的实验室 / 硬件 / 人物条目偶发链到错误 org，复现或引用前先打开官方页核对。

## 机制与架构图

```mermaid
flowchart LR
  SRC["awesome-physical-ai (natnew 262/384)"] --> GRP["Production Patterns / Reference Architectures"]
  GRP --> ENT["micro-ROS (ROS 2 Client Stack)"]
  MCU["Microcontrollers"] --> ENT
  EMB["Embedded Real-Time Components"] --> ENT
  ENT --> WIKI["VLA / Sim2Real 部署对照"]
  ENT --> LINK["官方入口 (micro.ros.org)"]
```

## 关联页面

- [awesome-physical-ai（natnew）](../entities/awesome-physical-ai-natnew.md)
- [awesome-physical-ai（aichr）](../entities/awesome-physical-ai-aichr.md)
- [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md)
- [Physical AI 策展清单对比](../comparisons/awesome-physical-ai-curated-lists.md)
- [Robot Control System Architecture · 机器人控制系统架构](../methods/robot-control-architecture.md)：将 ROS 2 通信协议延伸至微控制器与实时嵌入式节点，连接底层执行器接口与上层控制系统。
- [Robot Sensor Interface and Integration · 机器人传感器接口与集成](../methods/robot-sensor-integration.md)：支持在嵌入式微控制器端直接接入传感器数据并同步发布到 ROS 2 机器人软件系统。

## 参考来源

- [`sources/repos/pai_awesome_resource_262_micro-ros.md`](../../sources/repos/pai_awesome_resource_262_micro-ros.md) — 本条目策展摘录
- [`sources/repos/awesome-physical-ai-union-catalog.md`](../../sources/repos/awesome-physical-ai-union-catalog.md) — 双清单并集目录
- [sources/repos/awesome-physical-ai-natnew.md](../../sources/repos/awesome-physical-ai-natnew.md)
- [sources/repos/awesome-physical-ai-aichr.md](../../sources/repos/awesome-physical-ai-aichr.md)
- 主链接：<https://micro.ros.org/>

## 推荐继续阅读

- [natnew/awesome-physical-ai](https://github.com/natnew/awesome-physical-ai)
- [aichr/awesome-physical-ai](https://github.com/aichr/awesome-physical-ai)
- [原文 / 官方入口](https://micro.ros.org/)
