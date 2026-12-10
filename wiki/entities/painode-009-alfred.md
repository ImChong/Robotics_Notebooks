---
type: entity
tags: [curated-index, physical-ai, awesome-physical-ai, benchmark]
status: complete
updated: 2026-09-20
summary: "Vision-language benchmark for household instruction following and embodied task completion."
related:
  - ../entities/awesome-physical-ai-natnew.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../methods/vla.md
  - ../concepts/sim2real.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
sources:
  - ../../sources/repos/pai_awesome_benchmark_009_alfred.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
original: ../../sources/repos/pai_awesome_benchmark_009_alfred.md
---

# ALFRED

**ALFRED** 收录于 awesome-physical-ai（natnew）**第 009/384** 条，分组 **Benchmarks**。本页是 **清单索引**：给出它在清单中的位置与官方入口，细节以官方文档 / 原文为准。

## 一句话定义

Vision-language benchmark for household instruction following and embodied task completion.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| PAI | Physical AI | 具身/物理智能策展主题 |
| VLA | Vision-Language-Action | 语言条件操作评测主线 |
| RL | Reinforcement Learning | 任务套件常用训练范式 |

## 为什么重要

- Vision-language benchmark for household instruction following and embodied task completion.
- 想横向对照同一分组的其他工作，可以从 [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md) 逐条展开。
- 两份清单合并去重：同一条目只有这一页，出处见下方「参考来源」。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 009/384 |
| 分组 | Benchmarks |
| 来源清单 | natnew |
| 主链接 | <https://askforalfred.com/> |

## 核心原理

Vision-language benchmark for household instruction following and embodied task completion.

该条目在 Physical AI 清单中的角色是 **benchmark**，分组 **Benchmarks**。本页只给出清单里的问题设定与入口链接，不转载外部营销页或课程大纲。

这一页的用处是从清单跳到可核对的官方入口；机制细节、API 与版本以官方文档为准。

```mermaid
flowchart LR
    List["awesome-physical-ai 清单 (natnew 009/384 / Benchmarks)"] --> Index["本页角色: ALFRED 清单索引 (家务指令跟随与具身任务评测)"]
    Index --> Site["官方基准入口 (askforalfred.com)"]
    Site --> Eval["对应具身评测闭环: 指令理解 (第 1 层) 与任务成功率评测 (第 3 层)"]
```

## 工程实践

| 字段 | 内容 |
|------|------|
| 官方入口 | <https://askforalfred.com/> |
| 开源核查 | 归档源自策展清单 `natnew/awesome-physical-ai @ 57063b6`；已核对 <https://askforalfred.com/> 主页可达 |

使用前先确认链接指向的是官方仓 / 文档，而不是镜像或过期 fork。

## 源码运行时序图

不适用：本页为 `awesome-physical-ai` 策展清单基准条目索引（无本页直接归档的训练代码仓），基准协议与代码见官方主页说明。

## 局限与风险

- 不要把 Awesome 摘要当成完整方法证明或合规结论。
- 同名 GitHub 仓（natnew vs aichr）条目链接可能不同；以本页主链接与技术地图为准。
- 清单中的实验室 / 硬件 / 人物条目偶发链到错误 org，复现或引用前先打开官方页核对。

## 关联页面

- [awesome-physical-ai（natnew）](../entities/awesome-physical-ai-natnew.md)
- [awesome-physical-ai（aichr）](../entities/awesome-physical-ai-aichr.md)
- [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md)
- [Physical AI 策展清单对比](../comparisons/awesome-physical-ai-curated-lists.md)
- [具身大模型评测基准选型闭环知识链](../queries/embodied-eval-benchmark-selection-loop.md) — 家务指令跟随 + 具身任务完成度评测，落在该闭环第 ③ 层「策略任务成功率评测」；语言条件的子目标判定同时触及第 ① 层「具身大脑」的指令理解

- [具身智能体评测方法](../methods/embodied-agent-benchmarking.md)：对照任务设置、接口与评估指标。
- [AI 模型与智能体基准评测](../methods/ai-benchmark-evaluation.md)：对照数据、评测协议与指标。

## 参考来源

- [`sources/repos/pai_awesome_benchmark_009_alfred.md`](../../sources/repos/pai_awesome_benchmark_009_alfred.md) — 本条目策展摘录
- [`sources/repos/awesome-physical-ai-union-catalog.md`](../../sources/repos/awesome-physical-ai-union-catalog.md) — 双清单并集目录
- [sources/repos/awesome-physical-ai-natnew.md](../../sources/repos/awesome-physical-ai-natnew.md)
- [sources/repos/awesome-physical-ai-aichr.md](../../sources/repos/awesome-physical-ai-aichr.md)
- 主链接：<https://askforalfred.com/>

## 推荐继续阅读

- [natnew/awesome-physical-ai](https://github.com/natnew/awesome-physical-ai)
- [aichr/awesome-physical-ai](https://github.com/aichr/awesome-physical-ai)
- [原文 / 官方入口](https://askforalfred.com/)
