---
type: entity
tags: [paper, curated-index, awesome-sim2real, longchao-sim2real]
status: complete
updated: 2027-01-02
arxiv: "2101.11992"
summary: "LongchaoDa AwesomeSim2Real 收录；分组 Action / Action Delay。 本页是清单索引，细节以原文为准。"
related:
  - ../entities/awesome-sim2real.md
  - ../overview/lc-awesome-sim2real-technology-map.md
  - ../concepts/sim2real.md
  - ../methods/reinforcement-learning.md
  - ../tasks/locomotion.md
  - ../tasks/manipulation.md
sources:
  - ../../sources/papers/lc_awesome_sim2real_2101_11992_acting-in-delayed-environments-with-non.md
  - ../../sources/papers/lc_awesome_sim2real_catalog.md
  - ../../sources/repos/awesome-sim2real.md
original: ../../sources/papers/lc_awesome_sim2real_2101_11992_acting-in-delayed-environments-with-non.md
authors:
  - "Esther Derman"
  - "Gal Dalal"
  - "Shie Mannor"
institutions: [nvidia]
---

# Acting in delayed environments with non-stationary markov policies

**Acting in delayed environments with non-stationary markov policies** 收录于 [AwesomeSim2Real](https://github.com/LongchaoDa/AwesomeSim2Real) **第 001/139** 篇，分组 **Action / Action Delay**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2101.11992v4 作者元数据](https://arxiv.org/abs/2101.11992v4)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2101.11992v4) 中明确匹配的已注册机构：Nvidia。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

LongchaoDa AwesomeSim2Real 收录；分组 Action / Action Delay。 本页是清单索引，细节以原文为准。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 仿真策略迁移到真机 |
| MDP | Markov Decision Process | 状态–动作–转移–奖励形式化 |
| DR | Domain Randomization | 域随机化 |
| FM | Foundation Model | 大模型/基础模型增强迁移 |

## 为什么重要

- LongchaoDa AwesomeSim2Real 收录；分组 Action / Action Delay。 本页是清单索引，细节以原文为准。
- 想横向对照同一分组的其他工作，可以从 [AwesomeSim2Real 技术地图](../overview/lc-awesome-sim2real-technology-map.md) 逐条展开。
- 顺着列表实体 [AwesomeSim2Real](../entities/awesome-sim2real.md) 与站内 Sim2Real 方法/任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart LR
  S["当前状态 s_t"] --> FM["近似前向模型 f：连续 m 次，依次施加待执行动作队列 a_(t-m)…a_(t-1)"]
  Q["待执行动作队列（长度 m）"] --> FM
  FM --> SH["推断的未来状态 ŝ_(t+m)"]
  SH --> POL["策略 π（Q 函数）选择 a_t"]
  POL --> Q
  POL --> BUF["长度 m 的样本缓冲：把 a_t 移位配到 (s_(t+m), r_(t+m), s_(t+m+1))"]
  BUF --> RB["回放缓冲 → Q-learning 更新"]
```

图依据：论文 §6 Delayed-Q 算法描述与 Fig.3；“a_t 移位进元组再入回放缓冲”依据 §6 末段；前向模型的具体形式见 §7（表格型迷宫用最高访问频率预测）。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 001/139 |
| 分组 | Action / Action Delay |
| 出处 | 见清单 / 原文 |
| 论文 | <https://arxiv.org/abs/2101.11992> |

## 核心机制（归纳）

### 策展导读要点

LongchaoDa AwesomeSim2Real 收录；分组 Action / Action Delay。 本页是清单索引，细节以原文为准。

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2101.11992) 为准。
- 横向对照请回到 [技术地图](../overview/lc-awesome-sim2real-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/lc-awesome-sim2real-technology-map.md) 的 **Action / Action Delay** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome 列表可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Acting in delayed environments with non-stationary markov policies」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Action / Action Delay**；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 源码运行时序图

**不适用**：截至本次核查，未确认该论文公开发布了可独立运行且已检出审计的官方源码仓库（仅论文 PDF/项目页，或所列代码库为空/待发布/尚未检索审计）。

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

## 常见误区与局限

1. 不要把 Awesome 条目的分组标签当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[AwesomeSim2Real](../entities/awesome-sim2real.md)
- 技术地图：[AwesomeSim2Real 技术地图](../overview/lc-awesome-sim2real-technology-map.md)
- 方法/任务：[sim2real.md](../concepts/sim2real.md)、[locomotion.md](../tasks/locomotion.md)
- [Value-based Reinforcement Learning（基于值函数的强化学习）](../methods/value-based-reinforcement-learning.md)：对照本文 Delayed-Q 算法所基于的 Q-learning 与值函数强化学习方法。

## 参考来源

- [`sources/papers/lc_awesome_sim2real_2101_11992_acting-in-delayed-environments-with-non.md`](../../sources/papers/lc_awesome_sim2real_2101_11992_acting-in-delayed-environments-with-non.md) — 本条目策展摘录
- [`sources/papers/lc_awesome_sim2real_catalog.md`](../../sources/papers/lc_awesome_sim2real_catalog.md) — 列表总表
- [`sources/repos/awesome-sim2real.md`](../../sources/repos/awesome-sim2real.md)
- 论文：<https://arxiv.org/abs/2101.11992>
- [arXiv PDF](https://arxiv.org/pdf/2101.11992)：已通读方法部分（实验与附录以略读为准）：§1 引言、§4 状态增广方法、§5 执行延迟 MDP、§6 Delayed-Q、§7 实验设定段。

## 推荐继续阅读

- [AwesomeSim2Real 仓库](https://github.com/LongchaoDa/AwesomeSim2Real)
- [原文](https://arxiv.org/abs/2101.11992)
