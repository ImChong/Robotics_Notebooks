---
type: entity
tags: [paper, curated-index, awesome-sim2real, longchao-sim2real]
status: complete
updated: 2027-01-02
arxiv: "2409.18382"
summary: "LongchaoDa AwesomeSim2Real 收录；分组 Reward / LLM-Based Reward Design。 本页是清单索引，细节以原文为准。"
related:
  - ../entities/awesome-sim2real.md
  - ../overview/lc-awesome-sim2real-technology-map.md
  - ../concepts/sim2real.md
  - ../methods/reinforcement-learning.md
  - ../tasks/locomotion.md
  - ../tasks/manipulation.md
sources:
  - ../../sources/papers/lc_awesome_sim2real_2409_18382_curricullm-automatic-task-curricula-desi.md
  - ../../sources/papers/lc_awesome_sim2real_catalog.md
  - ../../sources/repos/awesome-sim2real.md
original: ../../sources/papers/lc_awesome_sim2real_2409_18382_curricullm-automatic-task-curricula-desi.md
authors:
  - "Kanghyun Ryu"
  - "Qiayuan Liao"
  - "Zhongyu Li"
  - "Payam Delgosha"
  - "Koushil Sreenath"
  - "Negar Mehr"
institutions: [berkeley, uiuc]
---

# CurricuLLM

**CurricuLLM: Automatic Task Curricula Design for Learning Complex Robot Skills using Large Language Models** 收录于 [AwesomeSim2Real](https://github.com/LongchaoDa/AwesomeSim2Real) **第 079/139** 篇，分组 **Reward / LLM-Based Reward Design**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2409.18382v2 作者元数据](https://arxiv.org/abs/2409.18382v2)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2409.18382v2) 中明确匹配的已注册机构：University of California Berkeley、University of Illinois at Urbana-Champaign。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

LongchaoDa AwesomeSim2Real 收录；分组 Reward / LLM-Based Reward Design。 本页是清单索引，细节以原文为准。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 仿真策略迁移到真机 |
| MDP | Markov Decision Process | 状态–动作–转移–奖励形式化 |
| DR | Domain Randomization | 域随机化 |
| FM | Foundation Model | 大模型/基础模型增强迁移 |

## 为什么重要

- LongchaoDa AwesomeSim2Real 收录；分组 Reward / LLM-Based Reward Design。 本页是清单索引，细节以原文为准。
- 想横向对照同一分组的其他工作，可以从 [AwesomeSim2Real 技术地图](../overview/lc-awesome-sim2real-technology-map.md) 逐条展开。
- 顺着列表实体 [AwesomeSim2Real](../entities/awesome-sim2real.md) 与站内 Sim2Real 方法/任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    A["输入：目标任务描述 lT + 环境/机器人/状态变量描述 lE"] --> B["Step 1 课程设计：Curriculum Generation LLM<br/>输出子任务语言描述序列 l1…lN（最后一个即目标任务）"]
    B --> C["对第 n 个子任务 ln"]
    C --> D["Step 2 任务代码采样：Task Code Generation LLM<br/>输入 ln、lE、历史 h，采样 K 个 (reward, goal 分布) 代码"]
    D --> E["各候选在仿真中微调上一子任务策略 π*(n-1)，得 K 个候选策略"]
    E --> F["Step 3 最优策略选择：Policy Evaluation LLM<br/>读取各策略轨迹 rollout 统计 + 历史 h"]
    F --> G["选出 π*n，归档入策略库；更新历史 h"]
    G -->|"n 到 N 为止，否则 n+1"| C
    G --> H["最终得到目标任务策略"]
```

图依据：论文 §IV Method（Step 1–3）、Fig.1–3、Algorithm 1

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 079/139 |
| 分组 | Reward / LLM-Based Reward Design |
| 出处 | 见清单 / 原文 |
| 论文 | <https://arxiv.org/abs/2409.18382> |

## 核心机制（归纳）

### 策展导读要点

LongchaoDa AwesomeSim2Real 收录；分组 Reward / LLM-Based Reward Design。 本页是清单索引，细节以原文为准。

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2409.18382) 为准。
- 横向对照请回到 [技术地图](../overview/lc-awesome-sim2real-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/lc-awesome-sim2real-technology-map.md) 的 **Reward / LLM-Based Reward Design** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome 列表可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「CurricuLLM」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Reward / LLM-Based Reward Design**；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **LLM 自动课程校验：** 将 CurricuLLM 课程生成应用于复杂机器人技能训练时，须结合 `arXiv:2409.18382` 原文核对任务分解粒度与奖励一致性校验，避免 LLM 提案脱离物理可行域。

## 源码运行时序图

不适用：本页为 `LongchaoDa/AwesomeSim2Real @ 8bad5c3` 策展清单论文索引节点（清单未绑定独立官方代码仓库）；方法与实验详见 `arXiv:2409.18382` 原文。

## 局限与风险：常见误区

1. 不要把 Awesome 条目的分组标签当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[AwesomeSim2Real](../entities/awesome-sim2real.md)
- 技术地图：[AwesomeSim2Real 技术地图](../overview/lc-awesome-sim2real-technology-map.md)
- 方法/任务：[sim2real.md](../concepts/sim2real.md)、[locomotion.md](../tasks/locomotion.md)
- [Reinforcement Learning (RL, 强化学习)](../methods/reinforcement-learning.md)：对照利用大语言模型自动生成子任务课程与奖励代码以驱动复杂机器人技能强化学习的流程。

## 参考来源

- [`sources/papers/lc_awesome_sim2real_2409_18382_curricullm-automatic-task-curricula-desi.md`](../../sources/papers/lc_awesome_sim2real_2409_18382_curricullm-automatic-task-curricula-desi.md) — 本条目策展摘录
- [`sources/papers/lc_awesome_sim2real_catalog.md`](../../sources/papers/lc_awesome_sim2real_catalog.md) — 列表总表
- [`sources/repos/awesome-sim2real.md`](../../sources/repos/awesome-sim2real.md)
- 论文：<https://arxiv.org/abs/2409.18382>
- [arXiv PDF](https://arxiv.org/pdf/2409.18382)：已通读方法部分（实验与附录以略读为准）：§III 问题设定、§IV 方法（A 课程生成、B 任务代码生成、C 策略评估）、Algorithm 1

## 推荐继续阅读

- [AwesomeSim2Real 仓库](https://github.com/LongchaoDa/AwesomeSim2Real)
- [原文](https://arxiv.org/abs/2409.18382)

## Awesome Agentic Robots 导航补充

- **论文入口：** [arXiv:2409.18382](https://arxiv.org/abs/2409.18382)。
- **项目或官方发布入口：** [项目页](https://iconlab.negarmehr.com/CurricuLLM/)。
- **清单记录：** `survey_ax_2409_18382`；本次仅补充身份与链接，未重新通读或核验已有结论。
