---
type: entity
tags: [curated-index, physical-ai, awesome-physical-ai, hardware]
status: complete
updated: 2026-09-20
summary: "1M+ robots deployed."
related:
  - ../entities/awesome-physical-ai-aichr.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../methods/vla.md
  - ../concepts/sim2real.md
sources:
  - ../../sources/repos/pai_awesome_hardware_294_amazon-robotics.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
original: ../../sources/repos/pai_awesome_hardware_294_amazon-robotics.md
---

# Amazon Robotics

**Amazon Robotics** 收录于 awesome-physical-ai（aichr）**第 294/384** 条，分组 **Robot Platforms**。本页是 **清单索引**：给出它在清单中的位置与官方入口，细节以官方文档 / 原文为准。

## 一句话定义

1M+ robots deployed.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| PAI | Physical AI | 具身/物理智能策展主题 |
| DoF | Degrees of Freedom | 臂/人形自由度口径 |
| ROS | Robot Operating System | 常用驱动与中间件 |

## 为什么重要

- 1M+ robots deployed.
- 想横向对照同一分组的其他工作，可以从 [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md) 逐条展开。
- 两份清单合并去重：同一条目只有这一页，出处见下方「参考来源」。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 294/384 |
| 分组 | Robot Platforms |
| 来源清单 | aichr |
| 主链接 | <https://www.aboutamazon.com/news/operations/amazon-million-robots-ai-foundation-model> |

## 核心原理

1M+ robots deployed.

该条目在 Physical AI 清单中的角色是 **hardware**，分组 **Robot Platforms**。本页只给出清单里的问题设定与入口链接，不转载外部营销页或课程大纲。

这一页的用处是从清单跳到可核对的官方入口；机制细节、API 与版本以官方文档为准。

## 工程实践

| 字段 | 内容 |
|------|------|
| 官方入口 | <https://www.aboutamazon.com/news/operations/amazon-million-robots-ai-foundation-model> |
| 开源核查 | 归档源自策展清单 `aichr/awesome-physical-ai @ 7dc6a69`；工业商业仓储系统与闭源基础模型报道 |

使用前先确认链接指向的是官方仓 / 文档，而不是镜像或过期 fork。

## 源码运行时序图

不适用：Amazon Robotics 百万台仓储机器人车队与工业基础模型为商业闭源部署系统，无公开源代码仓库。

## 局限与风险

- 不要把 Awesome 摘要当成完整方法证明或合规结论。
- 同名 GitHub 仓（natnew vs aichr）条目链接可能不同；以本页主链接与技术地图为准。
- 清单中的实验室 / 硬件 / 人物条目偶发链到错误 org，复现或引用前先打开官方页核对。

## 机制与架构图

```mermaid
flowchart LR
  SRC["awesome-physical-ai (aichr 294/384)"] --> GRP["Robot Platforms (Hardware)"]
  GRP --> ENT["Amazon Robotics"]
  ENT --> SCALE["1M+ Robots Deployed"]
  ENT --> MODEL["AI Foundation Model"]
  SCALE --> MAP["Physical AI 技术地图 (DoF / ROS / VLA / Sim2Real)"]
  MODEL --> MAP
  ENT --> LINK["官方入口 (aboutamazon.com)"]
```

## 关联页面

- [awesome-physical-ai（natnew）](../entities/awesome-physical-ai-natnew.md)
- [awesome-physical-ai（aichr）](../entities/awesome-physical-ai-aichr.md)
- [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md)
- [Physical AI 策展清单对比](../comparisons/awesome-physical-ai-curated-lists.md)
- [Manipulation](../tasks/manipulation.md)：在仓储分拣、拣选与包裹处理场景中大规模应用视觉感知与自动化物体操作技术。
- [Robot Navigation Workflow · 机器人导航与路径执行](../methods/robot-navigation-workflow.md)：百万级仓储移动机器人车队的调度运行依赖高可靠的环境感知、路径规划与导航执行流程。

## 参考来源

- [`sources/repos/pai_awesome_hardware_294_amazon-robotics.md`](../../sources/repos/pai_awesome_hardware_294_amazon-robotics.md) — 本条目策展摘录
- [`sources/repos/awesome-physical-ai-union-catalog.md`](../../sources/repos/awesome-physical-ai-union-catalog.md) — 双清单并集目录
- [sources/repos/awesome-physical-ai-natnew.md](../../sources/repos/awesome-physical-ai-natnew.md)
- [sources/repos/awesome-physical-ai-aichr.md](../../sources/repos/awesome-physical-ai-aichr.md)
- 主链接：<https://www.aboutamazon.com/news/operations/amazon-million-robots-ai-foundation-model>

## 推荐继续阅读

- [natnew/awesome-physical-ai](https://github.com/natnew/awesome-physical-ai)
- [aichr/awesome-physical-ai](https://github.com/aichr/awesome-physical-ai)
- [原文 / 官方入口](https://www.aboutamazon.com/news/operations/amazon-million-robots-ai-foundation-model)
