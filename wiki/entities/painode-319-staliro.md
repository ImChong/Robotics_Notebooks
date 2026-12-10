---
type: entity
tags: [curated-index, physical-ai, awesome-physical-ai, resource]
status: complete
updated: 2026-12-10
summary: "Temporal-logic falsification framework for stress-testing control-system requirements."
related:
  - ../entities/awesome-physical-ai-natnew.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../concepts/sim2real.md
  - ../methods/vla.md
sources:
  - ../../sources/repos/pai_awesome_resource_319_s-taliro.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
original: ../../sources/repos/pai_awesome_resource_319_s-taliro.md
---

# S-TaLiRo

**S-TaLiRo** 收录于 awesome-physical-ai（natnew）**第 319/384** 条，分组 **Safety & Robustness**。本页是 **清单索引**：给出它在清单中的位置与官方入口，细节以官方文档 / 原文为准。

## 一句话定义

Temporal-logic falsification framework for stress-testing control-system requirements.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| PAI | Physical AI | 具身/物理智能策展主题 |
| VLA | Vision-Language-Action | 资源条目常见落点 |
| Sim2Real | Simulation to Real | 部署与迁移对照 |

## 为什么重要

- Temporal-logic falsification framework for stress-testing control-system requirements.
- 想横向对照同一分组的其他工作，可以从 [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md) 逐条展开。
- 两份清单合并去重：同一条目只有这一页，出处见下方「参考来源」。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 319/384 |
| 分组 | Safety & Robustness |
| 来源清单 | natnew |
| 主链接 | <https://sites.google.com/a/asu.edu/s-taliro/> |

## 核心原理

Temporal-logic falsification framework for stress-testing control-system requirements.

该条目在 Physical AI 清单中的角色是 **resource**，分组 **Safety & Robustness**。本页只给出清单里的问题设定与入口链接，不转载外部营销页或课程大纲。

这一页的用处是从清单跳到可核对的官方入口；机制细节、API 与版本以官方文档为准。

## 工程实践

| 字段 | 内容 |
|------|------|
| 官方入口 | <https://sites.google.com/a/asu.edu/s-taliro/> |
| 开源核查 | 以项目页 / GitHub 实际链接为准（清单可能滞后） |

使用前先确认链接指向的是官方仓 / 文档，而不是镜像或过期 fork。

## 机制与架构图

```mermaid
flowchart LR
    CAT["awesome-physical-ai (natnew #319/384)"] --> GRP["分组: Safety & Robustness (resource)"]
    GRP --> ENT["S-TaLiRo (时序逻辑证伪框架)"]
    ENT --> TEST["核心用途 (控制系统需求的压力测试与证伪)"]
    ENT --> OFF["官方入口 (ASU S-TaLiRo 项目页)"]
    ENT --> MAP["站内关联 (Physical AI 技术地图 / Sim2Real / VLA)"]
```

## 源码运行时序图

**不适用**：该条目在 `awesome-physical-ai` 清单中对应研究实验室、机器人平台厂商展示或非源码目录型工具索引，无直接关联的可克隆代码入口。

## 局限与风险

- 不要把 Awesome 摘要当成完整方法证明或合规结论。
- 同名 GitHub 仓（natnew vs aichr）条目链接可能不同；以本页主链接与技术地图为准。
- 清单中的实验室 / 硬件 / 人物条目偶发链到错误 org，复现或引用前先打开官方页核对。

## 关联页面

- [awesome-physical-ai（natnew）](../entities/awesome-physical-ai-natnew.md)
- [awesome-physical-ai（aichr）](../entities/awesome-physical-ai-aichr.md)
- [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md)
- [Physical AI 策展清单对比](../comparisons/awesome-physical-ai-curated-lists.md)
- [Engineering Simulation and Verification Workflow · 工程仿真建模与验证流程](../methods/engineering-simulation-workflow.md)：S-TaLiRo 通过时序逻辑证伪在仿真模型中自动搜索违背控制需求边界的反例，支撑系统验证闭环。
- [Robot Control System Architecture · 机器人控制系统架构](../methods/robot-control-architecture.md)：适用于对机器人分层控制系统及闭环控制律进行需求级的形式化压力测试与边界核查。

## 参考来源

- [`sources/repos/pai_awesome_resource_319_s-taliro.md`](../../sources/repos/pai_awesome_resource_319_s-taliro.md) — 本条目策展摘录
- [`sources/repos/awesome-physical-ai-union-catalog.md`](../../sources/repos/awesome-physical-ai-union-catalog.md) — 双清单并集目录
- [sources/repos/awesome-physical-ai-natnew.md](../../sources/repos/awesome-physical-ai-natnew.md)
- [sources/repos/awesome-physical-ai-aichr.md](../../sources/repos/awesome-physical-ai-aichr.md)
- 主链接：<https://sites.google.com/a/asu.edu/s-taliro/>

## 推荐继续阅读

- [natnew/awesome-physical-ai](https://github.com/natnew/awesome-physical-ai)
- [aichr/awesome-physical-ai](https://github.com/aichr/awesome-physical-ai)
- [原文 / 官方入口](https://sites.google.com/a/asu.edu/s-taliro/)
