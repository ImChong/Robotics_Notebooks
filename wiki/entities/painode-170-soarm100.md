---
type: entity
tags: [curated-index, physical-ai, awesome-physical-ai, hardware]
status: complete
updated: 2026-09-20
code: https://github.com/therobotstudio/so-arm100
summary: "Open-source anthropomorphic robot arm."
related:
  - ../entities/awesome-physical-ai-natnew.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../methods/vla.md
  - ../concepts/sim2real.md
  - ../overview/robot-open-source-wechat-githubstore-18-projects.md
sources:
  - ../../sources/repos/pai_awesome_hardware_170_so-arm100.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
  - ../../sources/blogs/wechat_githubstore_18_open_source_robot_projects.md
original: ../../sources/repos/pai_awesome_hardware_170_so-arm100.md
---

# SO-ARM100

**SO-ARM100** 收录于 awesome-physical-ai（natnew）**第 170/384** 条，分组 **Hardware Platforms**。本页是 **清单索引**：给出它在清单中的位置与官方入口，细节以官方文档 / 原文为准。

## 一句话定义

Open-source anthropomorphic robot arm.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| PAI | Physical AI | 具身/物理智能策展主题 |
| DoF | Degrees of Freedom | 臂/人形自由度口径 |
| ROS | Robot Operating System | 常用驱动与中间件 |

## 为什么重要

- Open-source anthropomorphic robot arm.
- 想横向对照同一分组的其他工作，可以从 [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md) 逐条展开。
- 两份清单合并去重：同一条目只有这一页，出处见下方「参考来源」。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 170/384 |
| 分组 | Hardware Platforms |
| 来源清单 | natnew |
| 主链接 | <https://github.com/TheRobotStudio/SO-ARM100> |
| 代码/仓库 | <https://github.com/therobotstudio/so-arm100> |

## 核心原理

Open-source anthropomorphic robot arm.

该条目在 Physical AI 清单中的角色是 **hardware**，分组 **Hardware Platforms**。本页只给出清单里的问题设定与入口链接，不转载外部营销页或课程大纲。

这一页的用处是从清单跳到可核对的官方入口；机制细节、API 与版本以官方文档为准。

## 工程实践

| 字段 | 内容 |
|------|------|
| 官方入口 | <https://github.com/TheRobotStudio/SO-ARM100> |
| 代码/仓库 | <https://github.com/therobotstudio/so-arm100> |
| 开源核查 | 已检出 `therobotstudio/so-arm100 @ 141aea7` 核对：仓库公开 CAD（STEP/STL）、BOM、组装指南（`SO100.md`）与 `Simulation/`（SO100/SO101 URDF 与 MJCF）；控制软件在下游 [LeRobot](./lerobot.md) 等栈完成 |

使用前先确认链接指向的是官方仓 / 文档，而不是镜像或过期 fork。

## 源码运行时序图

不适用：`therobotstudio/so-arm100 @ 141aea7` 为开源机械臂硬件工程与仿真模型仓库（含 `STEP/`、`STL/`、`3DPRINT.md`、`Simulation/SO100` 与 `Simulation/SO101` URDF/MJCF 模型，文档说明用 `rerun` 可视化 URDF），本身不包含舵机闭环控制节点或策略训练代码。

## 局限与风险

- 不要把 Awesome 摘要当成完整方法证明或合规结论。
- 同名 GitHub 仓（natnew vs aichr）条目链接可能不同；以本页主链接与技术地图为准。
- 清单中的实验室 / 硬件 / 人物条目偶发链到错误 org，复现或引用前先打开官方页核对。

## 机制与架构图

```mermaid
flowchart LR
    IDX["awesome-physical-ai (natnew 170/384)"] --> GRP["Hardware Platforms (hardware)"]
    GRP --> ENT["SO-ARM100"]
    ENT --> ARM["开源仿人机械臂 (Open-source Anthropomorphic Robot Arm)"]
    ARM --> SYS["自由度硬件与中间件接入 (DoF / ROS)"]
    SYS --> APP["策略训练与真机迁移 (VLA / Sim2Real)"]
    ENT -.->|"核对官方开源仓库"| REPO["GitHub 官方仓 (TheRobotStudio/SO-ARM100)"]
```

## 关联页面

- [awesome-physical-ai（natnew）](../entities/awesome-physical-ai-natnew.md)
- [awesome-physical-ai（aichr）](../entities/awesome-physical-ai-aichr.md)
- [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md)
- [Physical AI 策展清单对比](../comparisons/awesome-physical-ai-curated-lists.md)

- [机器人操作](../tasks/manipulation.md)：了解物体抓取与操作任务。
- [机器人操作系统与末端执行器](../methods/robotic-manipulation-systems.md)：了解机械臂、末端与控制接口。

## 参考来源

- [`sources/repos/pai_awesome_hardware_170_so-arm100.md`](../../sources/repos/pai_awesome_hardware_170_so-arm100.md) — 本条目策展摘录
- [`sources/repos/awesome-physical-ai-union-catalog.md`](../../sources/repos/awesome-physical-ai-union-catalog.md) — 双清单并集目录
- [sources/repos/awesome-physical-ai-natnew.md](../../sources/repos/awesome-physical-ai-natnew.md)
- [sources/repos/awesome-physical-ai-aichr.md](../../sources/repos/awesome-physical-ai-aichr.md)
- 主链接：<https://github.com/TheRobotStudio/SO-ARM100>

## 推荐继续阅读

- [natnew/awesome-physical-ai](https://github.com/natnew/awesome-physical-ai)
- [aichr/awesome-physical-ai](https://github.com/aichr/awesome-physical-ai)
- [原文 / 官方入口](https://github.com/TheRobotStudio/SO-ARM100)
- [wechat_githubstore_18_open_source_robot_projects.md](../../sources/blogs/wechat_githubstore_18_open_source_robot_projects.md)（GitHubStore 18 个开源项目清单收录；索引见 [机器人开源项目 18 例](../overview/robot-open-source-wechat-githubstore-18-projects.md)）
