---
type: entity
tags: [paper, curated-index, awesome-sim2real, longchao-sim2real]
status: complete
updated: 2027-01-02
arxiv: "1710.03641"
venue: "International Conference on Learning Representations"
summary: "LongchaoDa AwesomeSim2Real 收录；分组 Robotics Environments。 本页是清单索引，细节以原文为准。"
related:
  - ../entities/awesome-sim2real.md
  - ../overview/lc-awesome-sim2real-technology-map.md
  - ../concepts/sim2real.md
  - ../methods/reinforcement-learning.md
  - ../tasks/locomotion.md
  - ../tasks/manipulation.md
sources:
  - ../../sources/papers/lc_awesome_sim2real_1710_03641_continuous-adaptation-via-meta-learning.md
  - ../../sources/papers/lc_awesome_sim2real_catalog.md
  - ../../sources/repos/awesome-sim2real.md
original: ../../sources/papers/lc_awesome_sim2real_1710_03641_continuous-adaptation-via-meta-learning.md
authors:
  - "Maruan Al-Shedivat"
  - "Trapit Bansal"
  - "Yuri Burda"
  - "Ilya Sutskever"
  - "Igor Mordatch"
  - "Pieter Abbeel"
---

# Continuous Adaptation via Meta-Learning in Nonstationary and Competitive Envi...

**Continuous Adaptation via Meta-Learning in Nonstationary and Competitive Environments** 收录于 [AwesomeSim2Real](https://github.com/LongchaoDa/AwesomeSim2Real) **第 093/139** 篇，分组 **Robotics Environments**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:1710.03641v2 作者元数据](https://arxiv.org/abs/1710.03641v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

LongchaoDa AwesomeSim2Real 收录；分组 Robotics Environments。 本页是清单索引，细节以原文为准。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 仿真策略迁移到真机 |
| MDP | Markov Decision Process | 状态–动作–转移–奖励形式化 |
| DR | Domain Randomization | 域随机化 |
| FM | Foundation Model | 大模型/基础模型增强迁移 |

## 为什么重要

- LongchaoDa AwesomeSim2Real 收录；分组 Robotics Environments。 本页是清单索引，细节以原文为准。
- 想横向对照同一分组的其他工作，可以从 [AwesomeSim2Real 技术地图](../overview/lc-awesome-sim2real-technology-map.md) 逐条展开。
- 顺着列表实体 [AwesomeSim2Real](../entities/awesome-sim2real.md) 与站内 Sim2Real 方法/任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    subgraph TRAIN["训练时：Algorithm 1"]
        T1["采样相邻任务对 (Ti, Ti+1)"] --> T2["用 πθ 在 Ti 上采集 K 条轨迹"]
        T2 --> T3["多步元梯度更新（步长 α 可学习）得到 φ"]
        T3 --> T4["用 πφ 在 Ti+1 上采集轨迹并计算元损失"]
        T4 --> T5["同时更新 θ 与 α"]
    end
    subgraph EXEC["执行时：Algorithm 2"]
        E1["初始化 φ = θ*"] --> E2["用 πφ 解当前任务并收集轨迹"]
        E2 --> E3["重要性权重修正后更新 φ"]
        E3 --> E2
    end
    T5 -->|"得到 θ*, α*"| E1
```

图依据：论文 §3 方法（§3.1 MAML 概率视角、§3.2 持续适应，Fig.1、Algorithm 1 / 2，式 (6)(7)(9)）。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 093/139 |
| 分组 | Robotics Environments |
| 出处 | International Conference on Learning Representations |
| 论文 | <https://arxiv.org/abs/1710.03641> |

## 核心机制（归纳）

### 策展导读要点

LongchaoDa AwesomeSim2Real 收录；分组 Robotics Environments。 本页是清单索引，细节以原文为准。

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/1710.03641) 为准。
- 横向对照请回到 [技术地图](../overview/lc-awesome-sim2real-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/lc-awesome-sim2real-technology-map.md) 的 **Robotics Environments** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome 列表可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Continuous Adaptation via Meta-Learning in Nonstationary and Competitive Envi...」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Robotics Environments**；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **工程应用边界：** 已核对论文全文文本（`/tmp/b9_pdfs/1710.03641.txt`）；当前核心思想适合作为域适应/域随机化或延迟/鲁棒性对照机制引入现代强化学习或仿真平台（如 Isaac Lab / MuJoCo），而不必照搬原文早期实验环境栈。

### 源码运行时序图

**不适用**：已核对论文全文文本（`/tmp/b9_pdfs/1710.03641.txt`），Awesome Sim2Real 目录与原文中未直接绑定单独维护至今的官方可运行入口仓库（或属于综述/早期未释出源码论文），故不生成源码运行时序图。

## 局限与风险：常见误区

1. 不要把 Awesome 条目的分组标签当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[AwesomeSim2Real](../entities/awesome-sim2real.md)
- 技术地图：[AwesomeSim2Real 技术地图](../overview/lc-awesome-sim2real-technology-map.md)
- 方法/任务：[sim2real.md](../concepts/sim2real.md)、[locomotion.md](../tasks/locomotion.md)
- [Reinforcement Learning (RL, 强化学习)](../methods/reinforcement-learning.md)：对照结合元学习在非平稳与竞争环境中持续微调策略参数的强化学习框架。

## 参考来源

- [`sources/papers/lc_awesome_sim2real_1710_03641_continuous-adaptation-via-meta-learning.md`](../../sources/papers/lc_awesome_sim2real_1710_03641_continuous-adaptation-via-meta-learning.md) — 本条目策展摘录
- [`sources/papers/lc_awesome_sim2real_catalog.md`](../../sources/papers/lc_awesome_sim2real_catalog.md) — 列表总表
- [`sources/repos/awesome-sim2real.md`](../../sources/repos/awesome-sim2real.md)
- 论文：<https://arxiv.org/abs/1710.03641>
- [arXiv PDF](https://arxiv.org/pdf/1710.03641)：已通读方法部分（实验与附录以略读为准）：§1-2 引言与相关工作、§3 方法（3.1-3.2）、§4 实验设置开头

## 推荐继续阅读

- [AwesomeSim2Real 仓库](https://github.com/LongchaoDa/AwesomeSim2Real)
- [原文](https://arxiv.org/abs/1710.03641)
