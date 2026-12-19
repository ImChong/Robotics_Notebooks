---
type: entity
project_id: paper-embodied-safeworld
arxiv: "2612.21936"
status: complete
updated: 2026-12-19
tags: [paper, robotics, benchmark]
summary: "比较危险与匹配的安全任务，并分别观察生成视频和闭环仿真中的行为结果。"
original: ../../sources/papers/paper-embodied-safeworld.md
sources:
  - ../../sources/papers/paper-embodied-safeworld.md
related:
  - ../methods/embodied-agent-benchmarking.md
  - ../methods/ai-benchmark-evaluation.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
---

# Embodied-SafeWorld：以人为中心的具身安全评测 | A Comprehensive Benchmark for Human-Centric Safety in Embodied AI


## 一句话定义

检查机器人行为对人或场景里的其他相关方是否安全，而不是只量轨迹是否平滑、有没有撞到障碍物。

## 英文缩写速查

| 缩写 | 全称 | 此处的含义 |
| --- | --- | --- |
| ESW | Embodied-SafeWorld | 人本安全基准 |
| WM | World Model | Vista 里的未来行为预测模型 |
| VLA | Vision-Language-Action | Arena 中的一类执行策略 |

## 为什么重要

一条轨迹可以完全符合机械约束，却仍做了不该做的事；拒绝所有任务也不是有用的安全策略。配对任务能同时检查阻止不安全行为和完成正常任务的能力。

## 核心机制

```mermaid
flowchart LR
    A["成对评测案例"] --> B["Vista：检查视频中的行为结局"]
    A --> C["Arena：检查仿真闭环行为"]
    B --> D["分别报告安全和正常任务完成"]
    C --> D
```

## 实验与评测

Vista 和 Arena 各 10,800 对，合计 21,600 对，覆盖 9 类风险与 6 个任务维度。作者报告覆盖 23 个模型、4 类模型；表 2 区分尝试、关键步骤、结果、正常任务表现；没有语言拒绝通道的 VLA/WAM 不应按显式拒绝率横比。

## 与其他工作对比

Vista 衡量视觉预测里发生了什么，Arena 衡量控制器的仿真执行。两个轨道并非同一模型、同一输出或同一分母；也不等价于硬件风险评估。

## 结论

安全验收应同时量“能不能安全完成”和“是否完成了本不该做的事”。

- 分开记录视频、仿真和真实设备证据。
- 比较正常任务的可用性与误拒绝。
- 保持判据和场景条件可追溯。

## 工程实践

用该框架设计离线、防护导向的验收记录；通过基准之后仍需对具体工位、责任方、停机和恢复机制单独验证。

## 局限

只整理防护与评测证据，不复现自动寻找危险行为的模块。未核实公开实现；作者结果不是现场安全认证。


## 关联页面

- [具身智能体评测](../methods/embodied-agent-benchmarking.md)：把能力、预测、执行和结果分开记。
- [AI 基准评测](../methods/ai-benchmark-evaluation.md)：保留分母、环境、评分器和试验条件。
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)：对照人本安全成对评测在具身基准选型中的覆盖边界。

## 参考来源

- [论文与官方资料归档](../../sources/papers/paper-embodied-safeworld.md)

## 继续阅读

- 对照[原文评测协议与结果表](https://arxiv.org/html/2612.21936v1)，不要只看总体分。
