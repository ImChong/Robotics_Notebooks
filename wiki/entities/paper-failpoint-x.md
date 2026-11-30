---
type: entity
project_id: failpoint-x
arxiv: "2611.33769"
tags: [paper, robotics, ntu]
status: complete
updated: 2026-11-30
summary: "用同一个策略生成失败并初始化后训练，固定留出的失败状态起点比较人类接管学习。"
project: https://lzrbit.github.io/FailPoint_X/
original:
  - ../../sources/papers/failpoint-x_arxiv_2611_33769.md
sources:
  - ../../sources/papers/failpoint-x_arxiv_2611_33769.md
related:
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - ./paper-dtu-bench.md
  - ../../roadmap/depth-embodied-eval.md
---

# 从人类接管学习失败恢复 / FailPoint-X: A Policy-Matched, Failure-Anchored Benchmark for Offline VLA Post-Training from Human Takeovers

## 一句话定义

用同一个策略生成失败并初始化后训练，固定留出的失败状态起点比较人类接管学习。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VLA | Vision-Language-Action Model | 视觉语言动作模型 |
| BC | Behavior Cloning | 行为克隆 |
| RL | Reinforcement Learning | 强化学习 |

## 核心信息

- **作者／机构：** Zirui Li、Yujie Yan 等；南洋理工大学
- **提交／版本：** 11 月 25 日；[arXiv:2611.33769v1](https://arxiv.org/abs/2611.33769v1)
- **公开实现：** 论文指向的 GitHub 页面返回 404，项目页的数据下载链接尚未提供；公开项目页和回放不等于可运行评测。

## 为什么重要

不同起点和训练预算会把纠错数据价值与持续优化混在一起；只测救场也可能掩盖正常表现退化。

## 核心原理

1. 在 LIBERO-X 的 10 任务族收集 629 个自然失败，记录 2,823 次接管尝试；2,400 次恢复通过，2,320 条用于训练。
2. 固定 384 个留出失败区间中点，逐回合校验 MuJoCo 起始状态并清空策略历史和动作队列；统一判据和时限。训练比较克隆恢复、价值方法和持续示范。
3. 另从正常起点测保留能力，把结果作为探索性对照。

## 流程总览

```mermaid
flowchart LR
  A["固定 π₀.₅"] --> B
  B["收集自然失败"] --> C
  C["记录人类接管"] --> D
  D["匹配预算后训练"] --> E
  E["从留出失败中点恢复并检查正常起点"]
```

## 源码运行时序图

不适用。论文指向的 GitHub 页面返回 404，项目页的数据下载链接尚未提供；公开项目页和回放不等于可运行评测。

## 实验与评测

L1–L3 的 240 个失败起点、1,200 步预算和 12,134 次策略更新下，接管克隆 51.9%、示范对照 22.5%，差 29.4 个百分点（配对 95% CI 为 16.9–44.7）；价值方法 53.5%，未证实额外收益。正常起点 437 个有效样本的探索试验中，克隆为 14.0%，原策略为 43.9%；差 30.0 个百分点（未舍入口径）。

## 结论

用同一个策略生成失败并初始化后训练，固定留出的失败状态起点比较人类接管学习。

- 留存状态、原策略版本、失败时间窗和成功判据。
- DTU-Bench 改变执行中任务；FailPoint-X 保持目标不变，比较同一政策自然失败后如何恢复。
- 只有一个基座检查点、一位操作者和每种方法一次训练；SpaceMouse 命令步幅较小，正常起点限时结果与执行速度有混杂，不能外推真机。

## 与其他工作对比

- [DTU-Bench](paper-dtu-bench.md)：DTU-Bench 改变执行中任务；FailPoint-X 保持目标不变，比较同一政策自然失败后如何恢复。

## 工程实践

留存状态、原策略版本、失败时间窗和成功判据；用同一失败起点配对并另保留正常起点对照。

## 局限与风险

只有一个基座检查点、一位操作者和每种方法一次训练；SpaceMouse 命令步幅较小，正常起点限时结果与执行速度有混杂，不能外推真机。

## 关联页面

- [方法背景](../methods/imitation-learning.md)
- [相关任务](../tasks/manipulation.md)
- [学习路线 Stage 3](../../roadmap/depth-embodied-eval.md)

## 参考来源

- [原文核验与版本归档](../../sources/papers/failpoint-x_arxiv_2611_33769.md)


## 推荐继续阅读

- [原文入口](https://arxiv.org/abs/2611.33769v1) · [PDF](https://arxiv.org/pdf/2611.33769v1) · [HTML](https://arxiv.org/html/2611.33769v1)
- [作者提供的入口](https://lzrbit.github.io/FailPoint_X/)
