---
type: entity
tags: [curated-index, physical-ai, awesome-physical-ai, method]
status: complete
updated: 2026-12-10
original:
  - ../../sources/repos/pai_awesome_method_218_graspnet-1billion.md
summary: "Large-scale benchmark and dataset for robust 6-DoF grasp planning."
related:
  - ../entities/awesome-physical-ai-natnew.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
sources:
  - ../../sources/repos/pai_awesome_method_218_graspnet-1billion.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
---

# GraspNet-1Billion

**GraspNet-1Billion** 收录于 awesome-physical-ai（natnew）**第 218/384** 条，分组 **Manipulation**。本页是 **清单索引**：给出它在清单中的位置与官方入口，细节以官方文档 / 原文为准。

## 一句话定义

Large-scale benchmark and dataset for robust 6-DoF grasp planning.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| PAI | Physical AI | 具身/物理智能策展主题 |
| IL | Imitation Learning | 操作方法主线 |
| VLA | Vision-Language-Action | 语言条件操作 |

## 为什么重要

- Large-scale benchmark and dataset for robust 6-DoF grasp planning.
- 想横向对照同一分组的其他工作，可以从 [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md) 逐条展开。
- 两份清单合并去重：同一条目只有这一页，出处见下方「参考来源」。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 218/384 |
| 分组 | Manipulation |
| 来源清单 | natnew |
| 主链接 | <https://graspnet.net/> |

## 核心原理

Large-scale benchmark and dataset for robust 6-DoF grasp planning.

该条目在 Physical AI 清单中的角色是 **method**，分组 **Manipulation**。本页只给出清单里的问题设定与入口链接，不转载外部营销页或课程大纲。

这一页的用处是从清单跳到可核对的官方入口；机制细节、API 与版本以官方文档为准。

## 工程实践

| 字段 | 内容 |
|------|------|
| 官方入口 | <https://graspnet.net/> |
| 开源核查 | 以项目页 / GitHub 实际链接为准（清单可能滞后） |

使用前先确认链接指向的是官方仓 / 文档，而不是镜像或过期 fork。

## 源码运行时序图

**待核对**（当前仅完成 `awesome-physical-ai` #218 策展清单条目与 `graspnet.net` 数据集/基准入口归档，尚未接入独立 GraspNet baseline 训练仓库进行分析）。

## 局限与风险

- 不要把 Awesome 摘要当成完整方法证明或合规结论。
- 同名 GitHub 仓（natnew vs aichr）条目链接可能不同；以本页主链接与技术地图为准。
- 清单中的实验室 / 硬件 / 人物条目偶发链到错误 org，复现或引用前先打开官方页核对。

## 机制与架构图

```mermaid
flowchart LR
    IDX["awesome-physical-ai (natnew 218/384)"] --> GRP["Manipulation (method)"]
    GRP --> ENT["GraspNet-1Billion"]
    ENT --> DS["大规模基准与数据集 (Large-scale Benchmark & Dataset)"]
    DS --> GRASP["鲁棒 6-DoF 抓取规划 (Robust 6-DoF Grasp Planning)"]
    GRASP --> SYS["站内关联主题 (IL / VLA / Manipulation)"]
    ENT -.->|"核对官方入口"| DOC["项目主页 (graspnet.net)"]
```

## 关联页面

- [awesome-physical-ai（natnew）](../entities/awesome-physical-ai-natnew.md)
- [awesome-physical-ai（aichr）](../entities/awesome-physical-ai-aichr.md)
- [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md)
- [Physical AI 策展清单对比](../comparisons/awesome-physical-ai-curated-lists.md)

- [机器人操作](../tasks/manipulation.md)：了解抓取任务。
- [抓取位姿估计](../methods/grasp-pose-estimation.md)：了解六自由度抓取位姿。

## 参考来源

- [`sources/repos/pai_awesome_method_218_graspnet-1billion.md`](../../sources/repos/pai_awesome_method_218_graspnet-1billion.md) — 本条目策展摘录
- [`sources/repos/awesome-physical-ai-union-catalog.md`](../../sources/repos/awesome-physical-ai-union-catalog.md) — 双清单并集目录
- [sources/repos/awesome-physical-ai-natnew.md](../../sources/repos/awesome-physical-ai-natnew.md)
- [sources/repos/awesome-physical-ai-aichr.md](../../sources/repos/awesome-physical-ai-aichr.md)
- 主链接：<https://graspnet.net/>

## 推荐继续阅读

- [natnew/awesome-physical-ai](https://github.com/natnew/awesome-physical-ai)
- [aichr/awesome-physical-ai](https://github.com/aichr/awesome-physical-ai)
- [原文 / 官方入口](https://graspnet.net/)
