---
type: entity
project_id: roborsibench
arxiv: "2612.25122"
project: https://scalelab-evolve.github.io/roborsibench.github.io/
tags: [paper, robotics, robot-learning]
status: complete
updated: 2026-12-18
original:
  - ../../sources/papers/roborsibench-arxiv-2612-25122.md
sources:
  - ../../sources/papers/roborsibench-arxiv-2612-25122.md
related:
  - ../methods/embodied-agent-benchmarking.md
  - ../methods/robot-agent-harness.md
summary: "把允许反复试错的练习与只能一次作答的考试分离。"
---

# RoboRSIBench：具身智能体递归自我改进基准 | RoboRSIBench: Benchmarking Recursive Self-Improvement in Embodied Agents

## 一句话定义

把允许反复试错的练习与只能一次作答的考试分离。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| RSI | Recursive Self-Improvement | 递归自我改进 |
| DAG | Directed Acyclic Graph | 有向无环技能依赖图 |
| API | Application Programming Interface | 与仿真器交互的接口 |

## 为什么重要

只观察练习成绩无法区分即时纠错、可保存的经验和迁移到目标任务的能力。

## 核心机制

30 项仿真任务采用课程与技能依赖组织。练习可重置但有控制步数预算；冻结带版本的经验，考试用冻结产物在单次试验中执行，然后比较零样本、直接练习和 DAG 技能迁移。

15 项盲测目标、每项五个留出种子：DAG 转移使 EmbodiedEvo 和 RPent 的自主成功率各提升 5.3 个百分点；表 9 同时出现负迁移。表 10 的 Supermarket B3 从 4.0 提升到 46.4 进度点，但仍 0/5 完成。附录 A/B 提供关键帧和任务依赖；DAG 可累积多项前置练习的预算，不能解释为等预算优势。

```mermaid
flowchart LR
    A["冻结零样本起点"] --> B["预算内练习和复位"] --> C["固化带版本的经验"] --> D["单次考试与独立判分"]
```

## 实验与评测

论文用 6,000 控制步的练习预算开展自我改进及迁移对照，并在考试侧做细粒度核验；控制步数不是大模型调用次数，也不是训练轨迹条数。

## 与其他工作对比

与现有具身评测基准（Table 1）相比，LIBERO、CALVIN、RoboTwin 2.0、RoboDojo 与 CaP-Bench 主要评估固定或零样本策略，未隔离练习历史与考试评测；EmbodiedCLBench 虽区分学习与测试以衡量组合迁移，但基于离线状态转移图、预渲染视图与离散动作，而非连续物理控制。RoboRSIBench 在连续物理仿真中按技能依赖有向无环图（DAG）组织任务，在匹配留出实例上对比 Zero-Shot、Direct Practice 与 DAG Transfer；在 15 项盲测目标（每项 5 种子）上，DAG 迁移使 EmbodiedEvo 与 RPent 的自主成功率各提升 5.3 个百分点（表 9 亦记录了负迁移案例）。

## 工程实践

为每次练习保存预算、计划、技能文件哈希和分数；考试锁定产物与初始条件，防止用考试失败反向更新经验。

## 局限与风险

覆盖的是指定的仿真任务；不能把对这些任务的改进等同于任意场景递归改进、权重升级或真实硬件效果。

## 结论

把允许反复试错的练习与只能一次作答的考试分离。 选型时以论文给定的任务、协议与证据范围为准。

## 关联页面

- [embodied-agent-benchmarking](../methods/embodied-agent-benchmarking.md)
- [robot-agent-harness](../methods/robot-agent-harness.md)

## 参考来源

- [原文与核查记录](../../sources/papers/roborsibench-arxiv-2612-25122.md)
- [arXiv v1](https://arxiv.org/abs/2612.25122v1) · [PDF](https://arxiv.org/pdf/2612.25122v1) · [作者项目页](https://scalelab-evolve.github.io/roborsibench.github.io/)

## 推荐继续阅读

- [embodied-agent-benchmarking](../methods/embodied-agent-benchmarking.md)：对照如何设计或选择实验。
- [robot-agent-harness](../methods/robot-agent-harness.md)：对照方法的邻近技术。
