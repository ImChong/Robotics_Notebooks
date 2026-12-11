---
type: entity
project_id: resop-sharing-corrections
tags: [paper, residual-policy, reinforcement-learning, manipulation]
status: complete
updated: 2026-12-10
arxiv: "2611.38517"
project: "https://huang2202.github.io/sharing-corrections/"
summary: "在冻结机器人策略上叠加跨任务共享的残差编辑器，成对记录救回和破坏的回合来量化正负迁移。"
original: ../../sources/papers/resop_sharing_corrections_arxiv_2611_38517.md
sources:
  - ../../sources/papers/resop_sharing_corrections_arxiv_2611_38517.md
related:
  - ../methods/residual-policy-learning.md
  - ../methods/robot-policy-learning.md
  - ../tasks/manipulation.md
  - ./libero-benchmark.md
---

# ReSOP：跨任务共享机器人动作修正 | Sharing Corrections across Tasks: A Study of Generalizable Action Editing for Pretrained Robot Policies

## 一句话定义

在冻结机器人策略上叠加跨任务共享的残差编辑器，成对记录救回和破坏的回合来量化正负迁移。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| RL | Reinforcement Learning | 编辑器的强化学习阶段 |
| SR | Success Rate | 任务均权后的成功指标 |
| TD3 | Twin Delayed Deep Deterministic Policy Gradient | 所比较的控制器训练配方之一 |

## 为什么重要

采集器按任务保存动作段转移，学习器均衡抽取示范和在线数据，用任务特定评论器训练共享编辑器。部署仅用基础策略、动作编辑器及其表示，无需目标任务评论器或更新。

## 核心机制与流程

```mermaid
flowchart LR
    A["冻结基础动作"]
    B["共享编辑器输出残差"]
    C["仿真回合执行"]
    D["按匹配回合计救回和破坏"]
    A --> B --> C --> D
```

## 工程实践

对每个任务同时报告基础成功率、配对挽救率和配对破坏率，按源任务覆盖分层；优先给稳定成功案例做动作幅度和安全回退检查。

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 实验与评测

LIBERO-130 用 112 个源任务训练，在 18 个编辑器留出任务上由 23.33% 提升至 57.56%、53.67%、50.00%；软惩罚方案破坏率约 4.9% 和 6.2%，有界输出方案 10.2%。四任务 RoboTwin 编辑器在源任务 74.6% → 84.1%，但另 12 项下降。

## 与其他工作对比

[对照：LIBERO](libero-benchmark.md)。LIBERO 是任务和评测平台；ReSOP 是叠加在冻结策略上的训练与诊断方法。源任务成功率不能替代留出评估；固定初始状态成对比较，净变化才等于救回占比减破坏占比。

## 结论

跨任务动作编辑要把源任务数量和回合破坏率列入验收。仅汇报修正后总体成功率，容易掩盖原策略已经擅长的任务退化。

## 局限与风险

留出只针对编辑器，基础策略已经在这些任务上微调，不是系统级零样本。上游 RLinf 不是本论文发布，未确认有可运行的 ReSOP 实现。

## 关联页面

- [残差策略学习](../methods/residual-policy-learning.md)
- [机器人策略学习](../methods/robot-policy-learning.md)
- [机器人操作](../tasks/manipulation.md)

## 参考来源

- [原文与核对归档](../../sources/papers/resop_sharing_corrections_arxiv_2611_38517.md)
- [arXiv 摘要](https://arxiv.org/abs/2611.38517v1) · [PDF](https://arxiv.org/pdf/2611.38517v1) · [原文 HTML](https://arxiv.org/html/2611.38517v1) · [项目主页](https://huang2202.github.io/sharing-corrections/)

## 推荐继续阅读

- [LIBERO](libero-benchmark.md)
