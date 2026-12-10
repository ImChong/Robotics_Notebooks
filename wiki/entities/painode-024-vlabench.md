---
type: entity
tags: [curated-index, physical-ai, awesome-physical-ai, benchmark]
status: complete
updated: 2026-09-20
summary: "Language-conditioned manipulation benchmark for VLAs."
related:
  - ../entities/awesome-physical-ai-aichr.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../methods/vla.md
  - ../concepts/sim2real.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
sources:
  - ../../sources/repos/pai_awesome_benchmark_024_vlabench.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
original: ../../sources/repos/pai_awesome_benchmark_024_vlabench.md
---

# VLABench

**VLABench** 收录于 awesome-physical-ai（aichr）**第 024/384** 条，分组 **Benchmarks**。本页是 **清单索引**：给出它在清单中的位置与官方入口，细节以官方文档 / 原文为准。

## 一句话定义

Language-conditioned manipulation benchmark for VLAs.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| PAI | Physical AI | 具身/物理智能策展主题 |
| VLA | Vision-Language-Action | 语言条件操作评测主线 |
| RL | Reinforcement Learning | 任务套件常用训练范式 |

## 为什么重要

- Language-conditioned manipulation benchmark for VLAs.
- 想横向对照同一分组的其他工作，可以从 [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md) 逐条展开。
- 两份清单合并去重：同一条目只有这一页，出处见下方「参考来源」。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 024/384 |
| 分组 | Benchmarks |
| 来源清单 | aichr |
| 主链接 | <https://vlabench.github.io/> |

## 核心原理

Language-conditioned manipulation benchmark for VLAs.

该条目在 Physical AI 清单中的角色是 **benchmark**，分组 **Benchmarks**。本页只给出清单里的问题设定与入口链接，不转载外部营销页或课程大纲。

这一页的用处是从清单跳到可核对的官方入口；机制细节、API 与版本以官方文档为准。

## 工程实践

| 字段 | 内容 |
|------|------|
| 官方入口 | <https://vlabench.github.io/> |
| 开源核查 | 归档源自策展清单 `natnew/awesome-physical-ai @ 57063b6` / `aichr @ 7dc6a69`；已核对 <https://vlabench.github.io/> 主页可达 |

使用前先确认链接指向的是官方仓 / 文档，而不是镜像或过期 fork。

## 源码运行时序图

不适用：本页为 `awesome-physical-ai` 策展清单基准条目索引（对应 VLA 语言条件操作评测首页，无本页直接归档的可运行仿真仓），详情以官方基准页面为准。

## 机制与架构图

```mermaid
flowchart LR
    CAT["awesome-physical-ai (aichr 024/384)"] --> INDEX["VLABench 清单索引页"]
    INDEX --> SITE["官方基准入口 (vlabench.github.io)"]
    SITE --> TASK["面向 VLA 的语言条件操作评测"]
    TASK --> EVAL["具身评测闭环第 ③ 层 (VLA 策略成功率入口)"]
    TASK --> PAPER["关联方法实证 (A3-VLA 注意力对齐微调)"]
```

## 局限与风险

- 不要把 Awesome 摘要当成完整方法证明或合规结论。
- 同名 GitHub 仓（natnew vs aichr）条目链接可能不同；以本页主链接与技术地图为准。
- 清单中的实验室 / 硬件 / 人物条目偶发链到错误 org，复现或引用前先打开官方页核对。

## 关联页面

- [awesome-physical-ai（natnew）](../entities/awesome-physical-ai-natnew.md)
- [awesome-physical-ai（aichr）](../entities/awesome-physical-ai-aichr.md)
- [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md)
- [Physical AI 策展清单对比](../comparisons/awesome-physical-ai-curated-lists.md)
- [具身大模型评测基准选型闭环知识链](../queries/embodied-eval-benchmark-selection-loop.md) — 面向 VLA 的语言条件操作评测，属该闭环第 ③ 层「策略任务成功率评测」的 VLA 侧入口
- [paper-a3-vla-attention-alignment](paper-a3-vla-attention-alignment.md) — A³-VLA（VLABench 上的注意力对齐微调）

- [视觉–语言–动作模型](../methods/vla.md)：了解视觉、语言与动作接口。
- [具身智能体评测方法](../methods/embodied-agent-benchmarking.md)：对照任务设置、接口与评估指标。

## 参考来源

- [`sources/repos/pai_awesome_benchmark_024_vlabench.md`](../../sources/repos/pai_awesome_benchmark_024_vlabench.md) — 本条目策展摘录
- [`sources/repos/awesome-physical-ai-union-catalog.md`](../../sources/repos/awesome-physical-ai-union-catalog.md) — 双清单并集目录
- [sources/repos/awesome-physical-ai-natnew.md](../../sources/repos/awesome-physical-ai-natnew.md)
- [sources/repos/awesome-physical-ai-aichr.md](../../sources/repos/awesome-physical-ai-aichr.md)
- 主链接：<https://vlabench.github.io/>

## 推荐继续阅读

- [natnew/awesome-physical-ai](https://github.com/natnew/awesome-physical-ai)
- [aichr/awesome-physical-ai](https://github.com/aichr/awesome-physical-ai)
- [原文 / 官方入口](https://vlabench.github.io/)
