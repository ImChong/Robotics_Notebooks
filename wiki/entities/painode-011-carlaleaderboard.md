---
type: entity
tags: [curated-index, physical-ai, awesome-physical-ai, benchmark]
status: complete
updated: 2026-12-10
summary: "Standardized autonomous-driving benchmark emphasizing closed-loop safety and robustness."
related:
  - ../entities/awesome-physical-ai-natnew.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../methods/vla.md
  - ../concepts/sim2real.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
sources:
  - ../../sources/repos/pai_awesome_benchmark_011_carla-leaderboard.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
original: ../../sources/repos/pai_awesome_benchmark_011_carla-leaderboard.md
---

# CARLA Leaderboard

**CARLA Leaderboard** 收录于 awesome-physical-ai（natnew）**第 011/384** 条，分组 **Benchmarks**。本页是 **清单索引**：给出它在清单中的位置与官方入口，细节以官方文档 / 原文为准。

## 一句话定义

Standardized autonomous-driving benchmark emphasizing closed-loop safety and robustness.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| PAI | Physical AI | 具身/物理智能策展主题 |
| VLA | Vision-Language-Action | 语言条件操作评测主线 |
| RL | Reinforcement Learning | 任务套件常用训练范式 |

## 为什么重要

- Standardized autonomous-driving benchmark emphasizing closed-loop safety and robustness.
- 想横向对照同一分组的其他工作，可以从 [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md) 逐条展开。
- 两份清单合并去重：同一条目只有这一页，出处见下方「参考来源」。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 011/384 |
| 分组 | Benchmarks |
| 来源清单 | natnew |
| 主链接 | <https://leaderboard.carla.org/> |

## 核心原理

Standardized autonomous-driving benchmark emphasizing closed-loop safety and robustness.

该条目在 Physical AI 清单中的角色是 **benchmark**，分组 **Benchmarks**。本页只给出清单里的问题设定与入口链接，不转载外部营销页或课程大纲。

这一页的用处是从清单跳到可核对的官方入口；机制细节、API 与版本以官方文档为准。

## 工程实践

| 字段 | 内容 |
|------|------|
| 官方入口 | <https://leaderboard.carla.org/> |
| 开源核查 | 以项目页 / GitHub 实际链接为准（清单可能滞后） |

使用前先确认链接指向的是官方仓 / 文档，而不是镜像或过期 fork。

## 机制与架构图

```mermaid
flowchart LR
    CAT["awesome-physical-ai (natnew 011/384)"] --> INDEX["CARLA Leaderboard 清单索引页"]
    INDEX --> SITE["官方基准入口 (leaderboard.carla.org)"]
    SITE --> TASK["闭环自动驾驶安全与鲁棒性评测"]
    TASK --> EVAL["具身评测闭环第 ③ 层 (闭环成功率 vs 开环回放)"]
```

## 源码运行时序图

**不适用**：该条目在 `awesome-physical-ai` 清单中属于基准榜单、教材书籍、开源社区、企业/实验室机构、学术会议、课程、数据集或期刊目录条目，未绑定独立可运行的程序源代码仓库。

## 局限与风险

- 不要把 Awesome 摘要当成完整方法证明或合规结论。
- 同名 GitHub 仓（natnew vs aichr）条目链接可能不同；以本页主链接与技术地图为准。
- 清单中的实验室 / 硬件 / 人物条目偶发链到错误 org，复现或引用前先打开官方页核对。

## 关联页面

- [awesome-physical-ai（natnew）](../entities/awesome-physical-ai-natnew.md)
- [awesome-physical-ai（aichr）](../entities/awesome-physical-ai-aichr.md)
- [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md)
- [Physical AI 策展清单对比](../comparisons/awesome-physical-ai-curated-lists.md)
- [具身大模型评测基准选型闭环知识链](../queries/embodied-eval-benchmark-selection-loop.md) — 闭环驾驶评测且强调安全与鲁棒性，属该闭环第 ③ 层「策略任务成功率评测」的闭环（非开环回放）口径参照
- [Embodied Agent Benchmarking · 具身智能体评测方法](../methods/embodied-agent-benchmarking.md)：提供标准化闭环仿真评测协议与安全违规指标，衡量具身驾驶策略在复杂交通中的鲁棒性。
- [Robot Navigation Workflow · 机器人导航与路径执行](../methods/robot-navigation-workflow.md)：对应闭环环境下结合多传感器感知、路径规划与安全约束执行的自主导航评测流程。

## 参考来源

- [`sources/repos/pai_awesome_benchmark_011_carla-leaderboard.md`](../../sources/repos/pai_awesome_benchmark_011_carla-leaderboard.md) — 本条目策展摘录
- [`sources/repos/awesome-physical-ai-union-catalog.md`](../../sources/repos/awesome-physical-ai-union-catalog.md) — 双清单并集目录
- [sources/repos/awesome-physical-ai-natnew.md](../../sources/repos/awesome-physical-ai-natnew.md)
- [sources/repos/awesome-physical-ai-aichr.md](../../sources/repos/awesome-physical-ai-aichr.md)
- 主链接：<https://leaderboard.carla.org/>

## 推荐继续阅读

- [natnew/awesome-physical-ai](https://github.com/natnew/awesome-physical-ai)
- [aichr/awesome-physical-ai](https://github.com/aichr/awesome-physical-ai)
- [原文 / 官方入口](https://leaderboard.carla.org/)
