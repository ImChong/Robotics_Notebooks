---
type: entity
title: "Robots Should Not Start Over（SnowBall）｜让机器人复用执行经验"
project_id: agentic-snowball
arxiv: "2612.05284"
project: https://robbyant-research.github.io/Agentic-SnowBall/
code: https://github.com/robbyant-research/Agentic-SnowBall
tags: [paper, robotics, manipulation, memory, robot-use-agent]
status: complete
updated: 2026-12-11
original:
  - ../../sources/papers/robots-should-not-start-over.md
  - ../../sources/repos/agentic-snowball.md
sources:
  - ../../sources/papers/robots-should-not-start-over.md
  - ../../sources/repos/agentic-snowball.md
related:
  - ../methods/agentic-manipulation-policies.md
  - ../tasks/manipulation.md
  - ../tasks/bimanual-manipulation.md
summary: "SnowBall 用操作历史中的真实动作与反馈建立包含适用条件、反例和出处的经验库，冻结执行 VLM 不改权重；RoboDojo 四任务留出设置的固定库对照为 35.5% 对 27.3%。"
---

# Robots Should Not Start Over（SnowBall）｜让机器人复用执行经验

## 一句话定义

冻结的视觉语言模型直接提出机器人动作；独立记忆智能体把执行记录变成可追溯、可修订、有条件的知识，让下一次执行不必从零开始。

## 英文缩写速查

| 缩写 | 英文全称 | 语境 |
| --- | --- | --- |
| VLM | Vision-Language Model | 冻结执行模型，读取观测与适用条件 |
| EEF | End Effector | 执行模型提出目标的末端执行器 |
| RGB-D | Red, Green, Blue and Depth | 现场图像和几何测量来源 |
| SR | Success Rate | 回合成功率，与过程分数分开 |

## 为什么重要

在[机器人操作](../tasks/manipulation.md)中，知道“上次怎样抓”还不够，也要知道条件变了没有、动作后的接触是否真的有效。SnowBall 把经验的**适用条件和观察证据**一起保存；例如[双臂操作](../tasks/bimanual-manipulation.md)中路径不可达时，可以参考过去用桌面中转、换手的例子，但仍需核对本体与当前位置。

## 核心机制

- 执行层把观测、机器人状态、工具与经验一起交给执行 VLM。支持先测量再动作，或先预览阶段计划、通过宿主检查后再执行到下一个观测边界；预览不是已执行。
- 记忆层区分原始证据、条件案例、可复用知识三层。案例链接观测和动作回执，知识保留适用边界和支持或反对的证据。新回合能检索、重测、继续验证并修订；更新的是外部记忆而不是模型权重。
- 与[智能体操作策略](../methods/agentic-manipulation-policies.md)中“直接调用低层动作”的分工一致，区别在于可维护的经验层和部署中跨回合的反馈闭环。

```mermaid
flowchart LR
  O["现场观测与任务"] --> V["冻结 VLM"]
  M["条件经验库"] --> V
  V --> H["宿主检查与执行"]
  H --> R["后续观测与动作回执"]
  R --> C["记忆智能体整理案例"]
  C --> M
```

## 工程实践：源码运行时序

`research/continual_experiment.py` 选择冻结实验输入；`research/run_episode.py` 从初始 SQLite 快照分出回合库，随后将收到的动作、观测及来源记录交给 session。公开终局经验整理结束之后才进行私有评估；协调器验证封存快照摘要后进入下一回合。

### 源码运行时序图

```mermaid
sequenceDiagram
  participant C as 连续实验协调器
  participant R as 单回合运行器
  participant V as 执行 VLM 与宿主
  participant M as 经验管理和 SQLite
  C->>R: 校验布局与上一轮快照后启动
  R->>M: 分出本轮工作快照
  R->>V: 发送公开观测与许可的记忆条目
  V-->>R: 提交或执行已检查动作并回传回执
  R->>M: 归档公开证据并整理终局记忆
  R-->>C: 给出评估报告和封存快照
  C->>C: 校验 SHA-256 后继承至下一轮
```

## 实验与评测

- **RoboDojo 总表（表 1）：** 五维过程评分 62.91，成功率 56.50%。成功按首次原生终局判决计算，不是每次规划调用的成功率。
- **固定库留出（图 7）：** 四任务、三种子，每任务每种子用 20 个设置建库；留出阶段比较两个固定库，在相同设置下任务平均成功率为 35.5% 和 27.3%，不是独立新任务。
- **真机：** 共享 Franka 硬件和任务调用预算，四项任务每条件各 10 次，SnowBall 30/40，Native Codex 17/40；本项不隔离经验模块对宿主接口的其他贡献。单独的 Piper 库迁移到 UR 与 ARX 分别为 14/20 对 11/20、9/20 对 7/20，规模小。

## 与其他工作对比

同属部署时自改进路线，SnowBall 将更新限定在外部条件经验：不同于继续训练低层策略，也不同于仅保留成功轨迹供上下文照抄。附录所测库中，完整三层可修订库的合并成功率 34.7%，无条件案例的两层库 32.3%，仅追加三层库 31.3%；这是四任务、每任务每种子 50 个设置的消融，与总榜不可混算。

## 结论

值得复用的是“动作回执—条件—证据”的组织方式；先在同任务留出布局上验证检索增益，再研究是否能移植到不同本体。

## 局限与风险

成功样本内的决策/token 减少包含幸存者筛选，不能直接解释为部署总成本下降。源码含 CPU 合成快照演示，但完整 RoboDojo 环境需要独立数据包与模型接口；运动预览与宿主约束不构成真机功能安全认证。已验证的是 CPU 合成快照交接，而非仿真或真机成绩复现。

## 关联页面

- [智能体操作策略](../methods/agentic-manipulation-policies.md) · [机器人操作](../tasks/manipulation.md) · [双臂操作](../tasks/bimanual-manipulation.md)

## 参考来源

- [作者原文与实验口径](../../sources/papers/robots-should-not-start-over.md)
- [官方源码与本次验证范围](../../sources/repos/agentic-snowball.md)

## 继续阅读

- [官方复现文档](https://github.com/robbyant-research/Agentic-SnowBall/blob/17a5d574ed2bc41015f77e5cb7298a503a06c438/docs/reproduction.md)
