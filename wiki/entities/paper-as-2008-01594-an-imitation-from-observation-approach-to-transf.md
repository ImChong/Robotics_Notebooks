---
type: entity
tags: [paper, curated-index, awesome-sim2real, longchao-sim2real]
status: complete
updated: 2027-01-02
arxiv: "2008.01594"
venue: "Advances in Neural Information Processing Systems"
summary: "LongchaoDa AwesomeSim2Real 收录；分组 Transition / Grounding Methods。 本页是清单索引，细节以原文为准。"
related:
  - ../entities/awesome-sim2real.md
  - ../overview/lc-awesome-sim2real-technology-map.md
  - ../concepts/sim2real.md
  - ../methods/reinforcement-learning.md
  - ../tasks/locomotion.md
  - ../tasks/manipulation.md
sources:
  - ../../sources/papers/lc_awesome_sim2real_2008_01594_an-imitation-from-observation-approach-t.md
  - ../../sources/papers/lc_awesome_sim2real_catalog.md
  - ../../sources/repos/awesome-sim2real.md
original: ../../sources/papers/lc_awesome_sim2real_2008_01594_an-imitation-from-observation-approach-t.md
authors:
  - "Siddharth Desai"
  - "Ishan Durugkar"
  - "Haresh Karnan"
  - "Garrett Warnell"
  - "Josiah Hanna"
  - "Peter Stone"
---

# An imitation from observation approach to transfer learning with dynamics mis...

**An imitation from observation approach to transfer learning with dynamics mismatch** 收录于 [AwesomeSim2Real](https://github.com/LongchaoDa/AwesomeSim2Real) **第 120/139** 篇，分组 **Transition / Grounding Methods**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2008.01594v3 作者元数据](https://arxiv.org/abs/2008.01594v3)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

LongchaoDa AwesomeSim2Real 收录；分组 Transition / Grounding Methods。 本页是清单索引，细节以原文为准。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 仿真策略迁移到真机 |
| MDP | Markov Decision Process | 状态–动作–转移–奖励形式化 |
| DR | Domain Randomization | 域随机化 |
| FM | Foundation Model | 大模型/基础模型增强迁移 |

## 为什么重要

- LongchaoDa AwesomeSim2Real 收录；分组 Transition / Grounding Methods。 本页是清单索引，细节以原文为准。
- 想横向对照同一分组的其他工作，可以从 [AwesomeSim2Real 技术地图](../overview/lc-awesome-sim2real-technology-map.md) 逐条展开。
- 顺着列表实体 [AwesomeSim2Real](../entities/awesome-sim2real.md) 与站内 Sim2Real 方法/任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    A["源环境 Ps（仿真器）与目标环境 Pt（真机）<br/>动力学不匹配"] --> B["智能体策略 π<br/>先在源环境预训练"]
    B --> C["在目标环境 rollout π<br/>得到状态转移轨迹 τt"]
    B --> D["在 grounded 源环境 rollout π<br/>得到轨迹 τg"]
    P["动作变换策略 πg(ã|s,a)<br/>先改写动作再送入源环境"] --> D
    C --> E["判别器 Dφ(s,a,s')<br/>区分 τg 与 τt 的转移"]
    D --> E
    E -->|"奖励 −log Dφ(s,a,s')<br/>策略梯度更新 θ"| P
    E -->|"梯度下降更新 φ"| E
    P --> F["在 grounded 源环境中优化 π（参数 η）"]
    F --> G["迁移到目标环境<br/>不满意则重复外层循环"]
    G --> C
```

图依据：论文 §3–§4 与 Algorithm 1（GARAT）。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 120/139 |
| 分组 | Transition / Grounding Methods |
| 出处 | Advances in Neural Information Processing Systems |
| 论文 | <https://arxiv.org/abs/2008.01594> |

## 核心机制（归纳）

### 策展导读要点

LongchaoDa AwesomeSim2Real 收录；分组 Transition / Grounding Methods。 本页是清单索引，细节以原文为准。

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2008.01594) 为准。
- 横向对照请回到 [技术地图](../overview/lc-awesome-sim2real-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/lc-awesome-sim2real-technology-map.md) 的 **Transition / Grounding Methods** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome 列表可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「An imitation from observation approach to transfer learning with dynamics mis...」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Transition / Grounding Methods**；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **工程应用边界：** 已核对论文全文文本（`/tmp/b9_pdfs/2008.01594.txt`）；当前核心思想适合作为域适应/域随机化或延迟/鲁棒性对照机制引入现代强化学习或仿真平台（如 Isaac Lab / MuJoCo），而不必照搬原文早期实验环境栈。

### 源码运行时序图

**不适用**：已核对论文全文文本（`/tmp/b9_pdfs/2008.01594.txt`），Awesome Sim2Real 目录与原文中未直接绑定单独维护至今的官方可运行入口仓库（或属于综述/早期未释出源码论文），故不生成源码运行时序图。

## 局限与风险：常见误区

1. 不要把 Awesome 条目的分组标签当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[AwesomeSim2Real](../entities/awesome-sim2real.md)
- 技术地图：[AwesomeSim2Real 技术地图](../overview/lc-awesome-sim2real-technology-map.md)
- 方法/任务：[sim2real.md](../concepts/sim2real.md)、[locomotion.md](../tasks/locomotion.md)
- [Imitation Learning (IL, 模仿学习)](../methods/imitation-learning.md)：了解用于对齐仿真与真实状态转移分布的模仿学习基础方法。

## 参考来源

- [`sources/papers/lc_awesome_sim2real_2008_01594_an-imitation-from-observation-approach-t.md`](../../sources/papers/lc_awesome_sim2real_2008_01594_an-imitation-from-observation-approach-t.md) — 本条目策展摘录
- [`sources/papers/lc_awesome_sim2real_catalog.md`](../../sources/papers/lc_awesome_sim2real_catalog.md) — 列表总表
- [`sources/repos/awesome-sim2real.md`](../../sources/repos/awesome-sim2real.md)
- 论文：<https://arxiv.org/abs/2008.01594>
- [arXiv PDF](https://arxiv.org/pdf/2008.01594)：已通读方法部分（实验与附录以略读为准）：§1 引言、§2 背景、§3 GAT as IfO、§4 GARAT 与 Algorithm 1

## 推荐继续阅读

- [AwesomeSim2Real 仓库](https://github.com/LongchaoDa/AwesomeSim2Real)
- [原文](https://arxiv.org/abs/2008.01594)
