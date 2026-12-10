---
type: entity
tags: [curated-index, physical-ai, awesome-physical-ai, resource]
status: complete
updated: 2026-12-10
code: https://github.com/ros2/ros2_ai
summary: "AI integration for ROS 2."
related:
  - ../entities/awesome-physical-ai-aichr.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../methods/vla.md
  - ../concepts/sim2real.md
sources:
  - ../../sources/repos/pai_awesome_resource_130_ros-2-ai.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
original: ../../sources/repos/pai_awesome_resource_130_ros-2-ai.md
---

# ROS 2 AI

**ROS 2 AI** 收录于 awesome-physical-ai（aichr）**第 130/384** 条，分组 **Frameworks & Libraries**。本页是 **清单索引**：给出它在清单中的位置与官方入口，细节以官方文档 / 原文为准。

## 一句话定义

AI integration for ROS 2.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| PAI | Physical AI | 具身/物理智能策展主题 |
| VLA | Vision-Language-Action | 资源条目常见落点 |
| Sim2Real | Simulation to Real | 部署与迁移对照 |

## 为什么重要

- AI integration for ROS 2.
- 想横向对照同一分组的其他工作，可以从 [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md) 逐条展开。
- 两份清单合并去重：同一条目只有这一页，出处见下方「参考来源」。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 130/384 |
| 分组 | Frameworks & Libraries |
| 来源清单 | aichr |
| 主链接 | <https://github.com/ros2/ros2_ai> |
| 代码/仓库 | <https://github.com/ros2/ros2_ai> |

## 核心原理

AI integration for ROS 2.

该条目在 Physical AI 清单中的角色是 **resource**，分组 **Frameworks & Libraries**。本页只给出清单里的问题设定与入口链接，不转载外部营销页或课程大纲。

这一页的用处是从清单跳到可核对的官方入口；机制细节、API 与版本以官方文档为准。

## 工程实践

| 字段 | 内容 |
|------|------|
| 官方入口 | <https://github.com/ros2/ros2_ai> |
| 代码/仓库 | <https://github.com/ros2/ros2_ai> |
| 开源核查 | 以项目页 / GitHub 实际链接为准（清单可能滞后） |

使用前先确认链接指向的是官方仓 / 文档，而不是镜像或过期 fork。

## 源码运行时序图

**不适用**：经核查 upstream 清单指向的 `https://github.com/ros2/ros2_ai`，执行 `git ls-remote` 返回 `Repository not found`（仓库当前不可达/未公开），无法读取代码入口并绘制时序图。

## 局限与风险

- 不要把 Awesome 摘要当成完整方法证明或合规结论。
- 同名 GitHub 仓（natnew vs aichr）条目链接可能不同；以本页主链接与技术地图为准。
- 清单中的实验室 / 硬件 / 人物条目偶发链到错误 org，复现或引用前先打开官方页核对。

## 机制与架构图

```mermaid
flowchart LR
    IDX["awesome-physical-ai (aichr 130/384)"] --> GRP["Frameworks & Libraries (resource)"]
    GRP --> ENT["ROS 2 AI"]
    ENT --> INT["AI 能力集成层 (AI Integration)"]
    INT --> ROS2["ROS 2 机器人中间件"]
    ROS2 --> APP["Physical AI 部署对照 (VLA / Sim2Real)"]
    ENT -.->|"核对官方仓与版本"| REPO["GitHub 官方仓 (ros2/ros2_ai)"]
```

## 关联页面

- [awesome-physical-ai（natnew）](../entities/awesome-physical-ai-natnew.md)
- [awesome-physical-ai（aichr）](../entities/awesome-physical-ai-aichr.md)
- [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md)
- [Physical AI 策展清单对比](../comparisons/awesome-physical-ai-curated-lists.md)
- [Robot Software System Integration · 机器人软件系统集成](../methods/robot-software-integration.md)：面向 ROS 2 生态提供 AI 能力接入方案，连接传感器话题、控制节点与外部推理服务。
- [Robot Agent Harness · 机器人智能体执行框架](../methods/robot-agent-harness.md)：为在 ROS 2 系统上运行的机器人智能体提供与底层消息通信及技能接口对接的执行框架支撑。

## 参考来源

- [`sources/repos/pai_awesome_resource_130_ros-2-ai.md`](../../sources/repos/pai_awesome_resource_130_ros-2-ai.md) — 本条目策展摘录
- [`sources/repos/awesome-physical-ai-union-catalog.md`](../../sources/repos/awesome-physical-ai-union-catalog.md) — 双清单并集目录
- [sources/repos/awesome-physical-ai-natnew.md](../../sources/repos/awesome-physical-ai-natnew.md)
- [sources/repos/awesome-physical-ai-aichr.md](../../sources/repos/awesome-physical-ai-aichr.md)
- 主链接：<https://github.com/ros2/ros2_ai>

## 推荐继续阅读

- [natnew/awesome-physical-ai](https://github.com/natnew/awesome-physical-ai)
- [aichr/awesome-physical-ai](https://github.com/aichr/awesome-physical-ai)
- [原文 / 官方入口](https://github.com/ros2/ros2_ai)
