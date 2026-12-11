---
type: entity
project_id: modo-sim
institutions: [independent-maintainer]
tags: [robot-learning, simulation, benchmark]
status: complete
updated: 2026-12-10
code: https://github.com/CLICKPCLICK/modo-sim
original:
  - ../../sources/repos/modo-sim.md
sources:
  - ../../sources/repos/modo-sim.md
related:
  - ../methods/generative-world-models.md
  - ../methods/engineering-simulation-workflow.md
summary: "在同一个 Push-T 任务上比较 MuJoCo 和学习式世界模型对 12 个策略的排序，区分闭环排名、真值动作回放误差和成功覆盖率。"
---

# Modo 混合仿真与策略排序保真度评测 / Modo: Hybrid Neuro-Physical Simulator and Fidelity Benchmark v0.1

## 一句话定义

在同一个 Push-T 任务上比较 MuJoCo 和学习式世界模型对 12 个策略的排序，区分闭环排名、真值动作回放误差和成功覆盖率。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| MMRV | Mean Maximum Rank Violation | 用真值性能差加权的排序违例指标 |
| IoU | Intersection over Union | 辅助比较目标和 T 块重合程度 |
| API | Application Programming Interface | 封装预测器输入及状态输出 |

## 为什么重要

| 项 | 内容 |
|---|---|
| 机构 | 独立维护项目 |
| 作者或维护者 | Priyanshu Yadav |

## 核心原理

v0.1 统一输入动作协议，闭环时每个环境的状态仍会让同一策略给出不同动作；另用 MuJoCo 真值动作序列做开环预测，不能把两条闭环轨迹说成完全相同动作。策略集由 10 个训练检查点加随机与保持参考组成，按目标区覆盖打分并计算秩相关。

```mermaid
flowchart LR
  N0["匹配初始种子与状态协议"] --> N1
  N1["分别运行 MuJoCo 和学习模型闭环"] --> N2
  N2["用真值动作做开环对照"] --> N3
  N3["计算 T 块覆盖率和排序偏差"] --> N4
  N4["用物理预言与冻结世界定边界"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant P0 as fidelity.py 读取实验配置
  participant P1 as MuJoCo 真值与缓存生成
  participant P2 as WorldModelAPI 运行开环及闭环
  participant P3 as Spearman 和 MMRV 汇总
  P0->>P1: 传递配置与固定种子
  P1->>P2: 执行案例
  P2->>P3: 收集结果
```

固定入口：[benchmarks/fidelity.py](https://github.com/CLICKPCLICK/modo-sim/blob/842a10c72ac3ab751254cddcdb057e890ef1ffaa/benchmarks/fidelity.py)。

## 工程实践

Apache-2.0 官方源码。DOI 24980993 对应 v0.3.0，v0.1 指评测协议而不是发行包编号；这次核对的是指定提交，未跑训练。

## 评测

官方 v0.1 CPU 世界模型各 3 个动力学训练种子，20 个 rollout 种子的表中 Spearman 0.87 ±0.01 和 0.88 ±0.02；对照物理 oracle 0.94，冻结世界 −0.38。README 旧 v0 另有 0.92，不与修正后的 v0.1 混用。

## 对比与消融

即使 oracle 有真实物理，闭环接口仍从连续位姿估算速度，接触使微小差异放大。增加专家数据主要降低覆盖偏差与开环误差，不足以证明排名改善。项目当前只覆盖平面的 Push-T；3DGS 是路线图，不等于已复现实景渲染。

## 局限与风险

只测一个平面任务；高相关也可能产生个别策略次序反转，不能用 Spearman 单值替代控制器的真值闭环验证。

## 结论

把 **用物理预言与冻结世界定边界** 作为单独验证步骤。

- 对照原文或项目固定条件复现 **匹配初始种子与状态协议**。
- 报告 **计算 T 块覆盖率和排序偏差** 时保留本页给出的数据与环境边界。
- 区分论文或维护者报告与本次静态核对，不将后者写成运行复现。

## 关联页面

- [Generative World Models (生成式世界模型)](../methods/generative-world-models.md)
- [Engineering Simulation and Verification Workflow · 工程仿真建模与验证流程](../methods/engineering-simulation-workflow.md)
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)

## 参考来源

- [modo-sim · repos](../../sources/repos/modo-sim.md)

## 推荐继续阅读

- [Modo: Hybrid Neuro-Physical Simulator and Fidelity Benchmark v0.1](https://github.com/CLICKPCLICK/modo-sim)
