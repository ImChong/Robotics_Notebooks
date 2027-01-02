---
type: entity
tags: [paper, curated-index, awesome-sim2real, longchao-sim2real, awesome-world-action-models-rcl]
status: complete
updated: 2027-01-02
arxiv: "1910.10897"
venue: "CoRL"
summary: "LongchaoDa AwesomeSim2Real 收录；分组 Robotics Environments。 本页是清单索引，细节以原文为准。"
related:
  - ../entities/awesome-sim2real.md
  - ../overview/lc-awesome-sim2real-technology-map.md
  - ../concepts/sim2real.md
  - ../methods/reinforcement-learning.md
  - ../tasks/locomotion.md
  - ../tasks/manipulation.md
  - paper-rcl-wam-robot-learning-control-survey.md
  - ../overview/rcl-awesome-wam-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/vla.md
sources:
  - ../../sources/papers/lc_awesome_sim2real_1910_10897_meta-world-a-benchmark-and-evaluation-fo.md
  - ../../sources/papers/lc_awesome_sim2real_catalog.md
  - ../../sources/repos/awesome-sim2real.md
  - ../../sources/papers/rcl_awesome_wam_ref_4c7d069bbfa0f1875587_meta-world-a-benchmark-and-evaluation-fo.md
  - ../../sources/papers/rcl_awesome_wam_catalog.md
  - ../../sources/repos/awesome-world-action-models-rcl.md
  - ../../sources/repos/farama-foundation-metaworld.md
original:
  - ../../sources/papers/lc_awesome_sim2real_1910_10897_meta-world-a-benchmark-and-evaluation-fo.md
authors:
  - "Tianhe Yu"
  - "Deirdre Quillen"
  - "Zhanpeng He"
  - "Ryan Julian"
  - "Avnish Narayan"
  - "Hayden Shively"
  - "Adithya Bellathur"
  - "Karol Hausman"
  - "Chelsea Finn"
  - "Sergey Levine"
---

# Meta-World

**Meta-World: A Benchmark and Evaluation for Multi-Task and Meta Reinforcement Learning** 收录于 [AwesomeSim2Real](https://github.com/LongchaoDa/AwesomeSim2Real) **第 096/139** 篇，分组 **Robotics Environments**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:1910.10897v2 作者元数据](https://arxiv.org/abs/1910.10897v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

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
  ENVS["Meta-World 任务库\n50 种 Sawyer 操作环境\n统一动作空间 / 39 维观测 / 结构化多组件奖励（0 到 10）"] --> PROTO{"评测协议"}
  PROTO --> MT["多任务 MT1 / MT10 / MT50\n单个任务条件策略，一般提供 one-hot 任务 ID\n目标与物体位置固定，在训练任务上评测"]
  PROTO --> ML1["元学习 ML1\n单一任务内 50 个训练位置 / 50 个留出位置\n目标不在观测中"]
  PROTO --> MLN["元学习 ML10 / ML45\n10 或 45 个元训练任务，留出 5 个测试任务\n不提供任务 ID，位置随机化"]
  MLN --> ADAPT["元测试：在新任务上少样本适应"]
  ML1 --> ADAPT
  MT --> SUCC
  ADAPT --> SUCC["统一成功率指标\n物体到目标距离 ‖o−g‖₂ < ε（如 5 cm）"]
```

图依据：论文 §4.2（动作、观测、奖励）、§4.3（评测协议与成功指标）。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 096/139 |
| 分组 | Robotics Environments |
| 出处 | CoRL |
| 论文 | <https://arxiv.org/abs/1910.10897> |

## 核心机制（归纳）

### 策展导读要点

LongchaoDa AwesomeSim2Real 收录；分组 Robotics Environments。 本页是清单索引，细节以原文为准。

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/1910.10897) 为准。
- 横向对照请回到 [技术地图](../overview/lc-awesome-sim2real-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/lc-awesome-sim2real-technology-map.md) 的 **Robotics Environments** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome 列表可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Meta-World」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Robotics Environments**；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant U as 示例调用者
  participant M as env_runtime.py
  participant F as make_envs
  participant E as Gymnasium 向量环境
  U->>M: 启动基准样例
  M->>F: 传入基准任务集合
  F->>E: 装配任务与随机采样包装层
  M->>E: 重置后用采样动作步进
  E->>M: 返回观测及终止信号
```

图覆盖当前官方 MetaWorld 仓的向量环境 smoke 示例。论文历史结果仍需锁定当时的协议。

> 核对依据（2026-12-07）：[`Farama-Foundation/Metaworld@72e9f672`](https://github.com/Farama-Foundation/Metaworld/tree/72e9f672f7055ba839e7606fbe3f0b5d01e2373c) 的 [`scripts/env_runtime.py`](https://github.com/Farama-Foundation/Metaworld/blob/72e9f672f7055ba839e7606fbe3f0b5d01e2373c/scripts/env_runtime.py)、[`metaworld/__init__.py`](https://github.com/Farama-Foundation/Metaworld/blob/72e9f672f7055ba839e7606fbe3f0b5d01e2373c/metaworld/__init__.py)。

## 常见误区

1. 不要把 Awesome 条目的分组标签当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

### 原文核对

Table 1 按十个种子报告任务平均最高成功率；MT-SAC 的 MT10 与 MT50 分别为 68.3% 与 38.5%，MT-PPO 的 MT50 为 35.4%。单任务三种子验证中 SAC 在全部 50 项取得非零成功。

不同任务用不同二值阈值，如抽屉开启 0.03 m、关闭 0.055 m，训练奖励不可直接替代成功。单任务验证与 MT/ML 主协议分开。

## 工程实践

保存基准版本、任务列表及训练与测试拆分。多任务学习与元学习使用各自评价协议。

## 局限

任务分布、奖励和采样方式影响结果。当前官方环境与初版论文的结果应按版本对应。

## 关联页面

- [机器人操作](../tasks/manipulation.md) — 延伸阅读，了解多任务机械臂操作。
- 列表实体：[AwesomeSim2Real](../entities/awesome-sim2real.md)
- 技术地图：[AwesomeSim2Real 技术地图](../overview/lc-awesome-sim2real-technology-map.md)
- 方法/任务：[sim2real.md](../concepts/sim2real.md)、[locomotion.md](../tasks/locomotion.md)

## 参考来源

- [可核查的官方代码归档](../../sources/repos/farama-foundation-metaworld.md)

- [`sources/papers/lc_awesome_sim2real_1910_10897_meta-world-a-benchmark-and-evaluation-fo.md`](../../sources/papers/lc_awesome_sim2real_1910_10897_meta-world-a-benchmark-and-evaluation-fo.md) — 本条目策展摘录
- [`sources/papers/lc_awesome_sim2real_catalog.md`](../../sources/papers/lc_awesome_sim2real_catalog.md) — 列表总表
- [`sources/repos/awesome-sim2real.md`](../../sources/repos/awesome-sim2real.md)
- 论文：<https://arxiv.org/abs/1910.10897>
- [`sources/papers/rcl_awesome_wam_ref_4c7d069bbfa0f1875587_meta-world-a-benchmark-and-evaluation-fo.md`](../../sources/papers/rcl_awesome_wam_ref_4c7d069bbfa0f1875587_meta-world-a-benchmark-and-evaluation-fo.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- [arXiv PDF](https://arxiv.org/pdf/1910.10897)：已通读方法部分（实验与附录以略读为准）：§3 问题设定、§4.2 动作 / 观测 / 奖励、§4.3 评测协议

## 推荐继续阅读

- [AwesomeSim2Real 仓库](https://github.com/LongchaoDa/AwesomeSim2Real)
- [原文](https://arxiv.org/abs/1910.10897)
