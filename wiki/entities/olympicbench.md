---
type: entity
project_id: olympicbench
tags: [robot-learning, simulation, benchmark]
status: complete
updated: 2026-12-10
code: https://github.com/reacher-z/OlympicBench
project: https://olympicbench.com/
original:
  - ../../sources/repos/olympicbench.md
sources:
  - ../../sources/repos/olympicbench.md
  - ../../sources/sites/olympicbench.md
related:
  - ../tasks/humanoid-locomotion.md
  - ../methods/embodied-agent-benchmarking.md
summary: "让编码智能体为模拟 Unitree G1 的体育任务提交控制器，再用 MuJoCo、有效尝试规则和多种子给分。"
---

# 人形机器人全身控制的体育任务基准 / OlympicBench: Can Agents Win Olympic Events?

## 一句话定义

让编码智能体为模拟 Unitree G1 的体育任务提交控制器，再用 MuJoCo、有效尝试规则和多种子给分。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| DoF | Degrees of Freedom | 仿真机器人模型使用的自由度口径 |
| WR | World Record | 用于评分的体育项目世界纪录刻度 |
| Elo | Elo Rating System | 榜单使用的对比评级表述，非通过率 |

## 为什么重要

| 项 | 内容 |
|---|---|
| 机构 | 项目维护者未在官方仓 README 标注统一机构 |
| 作者或维护者 | OlympicBench 贡献者（GitHub reacher-z） |

## 核心原理

v1.3.0 公开任务定义、基准评测与回放，仓库的评分在不同体育项目的量纲与锚点之间换算。以跳远为例，公开评测工具用 nominal seed 0 调试，正式评分由另一入口加载指定种子，汇总多次有效结果。

```mermaid
flowchart LR
  N0["选择项目任务和机器人模型"] --> N1
  N1["提交运动控制策略"] --> N2
  N2["在多个种子下仿真"] --> N3
  N3["过滤无效尝试并换算成绩"] --> N4
  N4["将版本与项目范围一致的结果汇总"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant P0 as grade.py 解析评估种子
  participant P1 as evaluate_event 运行跳远控制器
  participant P2 as MuJoCo 比赛结果聚合与评分
  P0->>P1: 传递配置与固定种子
  P1->>P2: 执行案例
```

固定入口：[harbor_tasks/olympics-long-jump/tests/grade.py](https://github.com/reacher-z/OlympicBench/blob/e4ad1b284201dfb3aca38c6afc0e404a747f6ef5/harbor_tasks/olympics-long-jump/tests/grade.py)。

## 工程实践

官方代码 Apache-2.0；运行时仅追踪体育跳远的基准入口。本次未运行模拟器、代理或实体机器人。

## 评测

公开榜单覆盖的是早期 13 个项目；列出的参评模型最好通过 9/13，手写参考策略另列 13/13。v1.3.0 任务包有 19 项，不能把早期分数换成 9/19。结果全为 43 DoF MuJoCo 模拟 G1，不是真机体育能力。

## 对比与消融

公开分数锚点为 650 分及至少 3/5 有效种子，并须没有完整性违规。和其他工作比较时要保留项目版本、尝试有效性、是否使用参考策略及种子配置；人类纪录只是评分刻度。

## 局限与风险

任务包和榜单版本不同；不能把 MuJoCo 仿真分数视为真机性能，或把人工参考控制器混作智能体的参评成绩。

## 结论

把 **将版本与项目范围一致的结果汇总** 作为单独验证步骤。

- 对照原文或项目固定条件复现 **选择项目任务和机器人模型**。
- 报告 **过滤无效尝试并换算成绩** 时保留本页给出的数据与环境边界。
- 区分论文或维护者报告与本次静态核对，不将后者写成运行复现。

## 关联页面

- [Humanoid Locomotion (人形机器人移动)](../tasks/humanoid-locomotion.md)
- [Embodied Agent Benchmarking · 具身智能体评测方法](../methods/embodied-agent-benchmarking.md)
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)

## 参考来源

- [olympicbench · repos](../../sources/repos/olympicbench.md)
- [olympicbench · sites](../../sources/sites/olympicbench.md)

## 推荐继续阅读

- [OlympicBench: Can Agents Win Olympic Events?](https://github.com/reacher-z/OlympicBench)
