---
type: entity
project_id: evosteer
arxiv: "2609.38661"
code: https://github.com/beita6969/evosteer
tags: [paper, language-model, evaluation]
status: complete
updated: 2026-12-15
summary: "读取当前执行历史估计继续执行的价值；用冻结参考分配子轨迹信用，并让候选技能经配对检验后再进入库。"
related:
  - ../methods/agent-planning-feedback.md
  - ../methods/ai-benchmark-evaluation.md
sources:
  - ../../sources/repos/beita6969-evosteer.md
  - ../../sources/papers/evosteer-arxiv.md

original:
  - ../../sources/papers/evosteer-arxiv.md
---

# 用参考轨迹反馈修正智能体编排 | EvoSteer: Online Self-Evolving Graph Orchestration via Reference-Anchored Credit Assignment

## 一句话定义

读取当前执行历史估计继续执行的价值；用冻结参考分配子轨迹信用，并让候选技能经配对检验后再进入库。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
| --- | --- | --- |
| TB | Trajectory Balance | 按轨迹分配学习信号的目标 |
| IID | Independent and Identically Distributed | 与训练同类的数据切分 |
| OOD | Out of Distribution | 独立的分布外评测任务 |

## 为什么重要

不同基座和测试分布需要重验；不能把离线题库上的提升当成生产系统的可靠性保证。

## 核心机制

调度策略每发出一个图操作，就交给冻结执行器应用，并接收执行特征和参考继续价值的估计。AnchorTB 将一段编辑序列相对冻结参考策略的概率与中间流、终局奖励对齐。候选技能则用独立评估预算和成对反事实试验验证，确认收益后进入技能菜单。

```mermaid
flowchart LR
  t["任务、当前图、预算"] --> act["选择一项合法图操作"]
  act --> exe["执行器返回反馈"]
  exe --> act
  exe --> credit["相对冻结参考估计训练信号"]
  credit --> act
  cand["候选技能"] --> trial["有技能与无技能的配对试验"]
  trial --> menu["保留、退役或继续积累证据"]
  menu --> act
```

## 实验与评测

论文测试 6 个 IID、6 个 OOD 基准。AIME 2026 有 30 题，其他基准各 128 项，主实验报告 5 次运行的均值与标准差。§5.3 比较固定图、去执行特征、去价值估计与去配对验证；执行器规模、候选撰写模型和多个运行预算分别报告。

## 与其他工作对比

- **vs 固定图编排（Fixed Graph，§5.3）**：静态工作流无法在执行过程中依据中间反馈重写图结构；§5.3 将 EvoSteer 与固定图基线在相同 IID/OOD 基准和运行预算下对照。
- **vs 无执行特征 / 无继续价值估计 / 无配对验证消融变体（§5.3）**：分别剥离执行特征、AnchorTB 参考锚定继续价值估计与独立配对检验门控，隔离在线图编排、子轨迹信用分配与候选技能统计准入各自的贡献。

## 结论

EvoSteer 通过逐步执行反馈修正任务图，以冻结策略为参照分配训练信号，并用配对数据门控技能入库。

- 把在线编排结构的收益与 AnchorTB 训练的增益分开做消融。
- 保持候选生成和后续验证实例的独立性，报告接受、退役及悬置的决策条件。
- 横比时记录执行器、基准切分和额外 API 成本；同一基准在不同设备下的时延不可直接替代。

## 源码运行时序图

[公开训练配置和固定版本](../../sources/repos/beita6969-evosteer.md)提供 CLI 到应用的运行链。

```mermaid
sequenceDiagram
  participant C as evosteer_cli
  participant A as EvoSteerApplication
  participant R as rollout/evosteer.py
  participant S as scoring/anchor_tb.py
  participant V as validated_admission.py
  C->>A: 载入论文配置并进入 train_batch
  A->>R: 采集当前和冻结参考轨迹
  R-->>A: 图编辑、执行反馈与结果
  A->>S: 以子轨迹与参考统计计算训练信号
  opt 到候选验证批次
    A->>V: 更新配对胜负证据
  end
  A-->>C: 批结果与检查点指标
```

## 工程实践与局限

配对检验的有效口径取决于独立抽样、候选验证记录及分配显著性预算。论文给出所测模型、工具环境和执行预算上的泛化结果，评估新环境需保留独立任务切分。

## 关联页面

- [智能体规划与反馈执行](../methods/agent-planning-feedback.md)
- [AI 模型与智能体基准评测](../methods/ai-benchmark-evaluation.md)

## 参考来源

- [官方实现静态核对](../../sources/repos/beita6969-evosteer.md)

- [论文与核对记录](../../sources/papers/evosteer-arxiv.md)

## 推荐继续阅读

- [论文原文](https://arxiv.org/abs/2609.38661)
