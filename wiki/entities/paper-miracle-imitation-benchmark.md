---
type: entity
project_id: miracle-imitation-benchmark
arxiv: "2612.16936"
code: https://github.com/Alonso94/MIRACLE
status: complete
updated: 2026-12-14
tags: [paper, imitation-learning, benchmark]
original:
  - ../../sources/papers/miracle_imitation_benchmark_arxiv_2612_16936.md
sources:
  - ../../sources/papers/miracle_imitation_benchmark_arxiv_2612_16936.md
related:
  - ../methods/embodied-agent-benchmarking.md
  - ../methods/imitation-learning.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
summary: "将不含专家动作的同一组示范提供给不同机器人，检查从观察学到的技能是否能跨机体和初始状态工作。"
---

# MIRACLE：跨机体无动作示范模仿评测 | MIRACLE: A Benchmark for Robot Imitation from Actionless Demonstrations under Embodiment Shift

Ali Younes、Vignesh Prasad、Davide Tateo、Georgia Chalvatzaki（达姆施塔特工大 PEARL Lab、Hessian.AI、隆德大学）。arXiv v1，2026 年 12 月 10 日提交、12 月 11 日列入 cs.RO。

## 一句话定义

将不含专家动作的同一组示范提供给不同机器人，检查从观察学到的技能是否能跨机体和初始状态工作。

## 英文缩写速查

| 缩写 | 英文全称 | 本文含义 |
|---|---|---|
| IfO | Imitation from Observation | 从没有可用动作标签的示范中模仿 |

## 为什么重要

如果训练与评测一直使用同一机器人或初始分布，高分不能说明跨控制接口适应能力。

## 核心机制

用不同控制接口与分级初始状态构造任务—机体组合，在仿真训练并校准 point-mass 的任务空间接口；再把固定策略移到 Franka，不在真机更新权重。

```mermaid
flowchart LR
    A["不含动作的共享示范"] --> B
    B["不同任务与控制接口训练"] --> C
    C["留出初始状态评测"] --> D
    D["在 Franka 零样本复测"]
```

## 实验与评测

主评测 600 次 Franka 试验；到达任务 300/300 指至少进入目标区一次，不要求终点停留。FixColour 的部分仿真满分检查点在真机得 0.00–0.70；另有 120 次应力测试未计入主评测。作者把测得的复位和动作回放进仿真，将物体朝向偏差和接触不一致列为可能成因，并未证明每次失效都归于同一原因。

## 与对照方法比较

量化失败时重放实际复位、动作，区分几何接触、初始偏差与控制接口。单任务分数不可靠地预测另一个任务或另一机体。

## 工程实践与局限

接触结果受物体初始朝向和摩擦等影响。开放评测和参考基线不自动覆盖真实工位配置。

## 源码运行时序图

静态核对 MIRACLE 与 Alfa-d 的 MIT 代码。仿真入口与真机评测入口分开；未运行训练、评测或硬件。

```mermaid
sequenceDiagram
    participant A as Alfa-d 作业入口
    participant E as Miracle-v0
    participant S as 环境评分器
    A->>E: 按配置创建任务与机体并 reset
    loop 一个仿真回合
        A->>E: 传入补齐至 30 维的动作
        E->>S: 对当前物理状态计分
        E-->>A: 返回观测与 info.eval_score
    end
    A->>A: 汇总并写出评测 CSV
```

## 结论

不要用最简单的到达任务推断装配等接触技能。跨机体检查至少按任务、控制接口和复位扰动三项拆分。

## 关联页面

- [Embodied Agent Benchmarking · 具身智能体评测方法](../methods/embodied-agent-benchmarking.md)
- [Imitation Learning (IL, 模仿学习)](../methods/imitation-learning.md)
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md) — 对照策略任务成功率评测与 sim↔real 校准口径

## 参考来源

- [原文核对归档](../../sources/papers/miracle_imitation_benchmark_arxiv_2612_16936.md) · [arXiv v1](https://arxiv.org/abs/2612.16936v1) · [PDF](https://arxiv.org/pdf/2612.16936v1) · [HTML](https://arxiv.org/html/2612.16936v1) · [作者资料](https://github.com/Alonso94/MIRACLE) · [Alfa-d 评测基线固定版本](https://github.com/Alonso94/Alfa-d/tree/a11e55fc6f24a56f8cbdce36e55e9f611ea2bd2f) · [固定源码快照](https://github.com/Alonso94/MIRACLE/tree/9290b1532f8c2643ac839e9bc3d6f22e6a1687bb)

## 推荐继续阅读

先对照§VII 与真机评分口径，再检验本地输入、控制接口及测量口径是否与原文一致。
