---
type: entity
tags: [curated-index, physical-ai, awesome-physical-ai, hardware]
status: complete
updated: 2026-12-10
summary: "General, low-cost, and intuitive teleoperation framework."
related:
  - ../entities/awesome-physical-ai-natnew.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../methods/vla.md
  - ../concepts/sim2real.md
sources:
  - ../../sources/repos/pai_awesome_hardware_161_gello.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
original: ../../sources/repos/pai_awesome_hardware_161_gello.md
---

# Gello

**Gello** 收录于 awesome-physical-ai（natnew）**第 161/384** 条，分组 **Hardware Platforms**。本页是 **清单索引**：给出它在清单中的位置与官方入口，细节以官方文档 / 原文为准。

## 一句话定义

General, low-cost, and intuitive teleoperation framework.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| PAI | Physical AI | 具身/物理智能策展主题 |
| DoF | Degrees of Freedom | 臂/人形自由度口径 |
| ROS | Robot Operating System | 常用驱动与中间件 |

## 为什么重要

- General, low-cost, and intuitive teleoperation framework.
- 想横向对照同一分组的其他工作，可以从 [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md) 逐条展开。
- 两份清单合并去重：同一条目只有这一页，出处见下方「参考来源」。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 161/384 |
| 分组 | Hardware Platforms |
| 来源清单 | natnew |
| 主链接 | <https://wuphilipp.github.io/gello/> |

## 核心原理

General, low-cost, and intuitive teleoperation framework.

该条目在 Physical AI 清单中的角色是 **hardware**，分组 **Hardware Platforms**。本页只给出清单里的问题设定与入口链接，不转载外部营销页或课程大纲。

这一页的用处是从清单跳到可核对的官方入口；机制细节、API 与版本以官方文档为准。

## 工程实践

| 字段 | 内容 |
|------|------|
| 官方入口 | <https://wuphilipp.github.io/gello/> |
| 开源核查 | 以项目页 / GitHub 实际链接为准（清单可能滞后） |

使用前先确认链接指向的是官方仓 / 文档，而不是镜像或过期 fork。

## 源码运行时序图

**不适用**：该条目在 `awesome-physical-ai` 清单中属于基准榜单、教材书籍、开源社区、企业/实验室机构、学术会议、课程、数据集或期刊目录条目，未绑定独立可运行的程序源代码仓库。

## 局限与风险

- 不要把 Awesome 摘要当成完整方法证明或合规结论。
- 同名 GitHub 仓（natnew vs aichr）条目链接可能不同；以本页主链接与技术地图为准。
- 清单中的实验室 / 硬件 / 人物条目偶发链到错误 org，复现或引用前先打开官方页核对。

## 机制与架构图

```mermaid
flowchart LR
    IDX["awesome-physical-ai (natnew 161/384)"] --> GRP["Hardware Platforms (hardware)"]
    GRP --> ENT["Gello"]
    ENT --> TELE["通用低成本直觉遥操作框架 (Teleoperation Framework)"]
    TELE --> ARM["多自由度机械臂控制接入 (DoF / ROS)"]
    ARM --> APP["数据采集与策略迁移 (VLA / Sim2Real)"]
    ENT -.->|"核对项目页与开源仓"| DOC["官方入口 (wuphilipp.github.io/gello)"]
```

## 关联页面

- [awesome-physical-ai（natnew）](../entities/awesome-physical-ai-natnew.md)
- [awesome-physical-ai（aichr）](../entities/awesome-physical-ai-aichr.md)
- [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md)
- [Physical AI 策展清单对比](../comparisons/awesome-physical-ai-curated-lists.md)

- [遥操作](../tasks/teleoperation.md)：了解操作员与机器人之间的接口。
- [机器人控制系统架构](../methods/robot-control-architecture.md)：了解指令、状态与执行接口。

## 参考来源

- [`sources/repos/pai_awesome_hardware_161_gello.md`](../../sources/repos/pai_awesome_hardware_161_gello.md) — 本条目策展摘录
- [`sources/repos/awesome-physical-ai-union-catalog.md`](../../sources/repos/awesome-physical-ai-union-catalog.md) — 双清单并集目录
- [sources/repos/awesome-physical-ai-natnew.md](../../sources/repos/awesome-physical-ai-natnew.md)
- [sources/repos/awesome-physical-ai-aichr.md](../../sources/repos/awesome-physical-ai-aichr.md)
- 主链接：<https://wuphilipp.github.io/gello/>

## 推荐继续阅读

- [natnew/awesome-physical-ai](https://github.com/natnew/awesome-physical-ai)
- [aichr/awesome-physical-ai](https://github.com/aichr/awesome-physical-ai)
- [原文 / 官方入口](https://wuphilipp.github.io/gello/)
