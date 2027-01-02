---
type: entity
tags: [paper, curated-index, awesome-sim2real, longchao-sim2real]
status: complete
updated: 2027-01-02
arxiv: "2303.00001"
summary: "LongchaoDa AwesomeSim2Real 收录；分组 Reward / Reward Shaping。 本页是清单索引，细节以原文为准。"
related:
  - ../entities/awesome-sim2real.md
  - ../overview/lc-awesome-sim2real-technology-map.md
  - ../concepts/sim2real.md
  - ../methods/reinforcement-learning.md
  - ../tasks/locomotion.md
  - ../tasks/manipulation.md
sources:
  - ../../sources/papers/lc_awesome_sim2real_2303_00001_reward-design-with-language-models.md
  - ../../sources/papers/lc_awesome_sim2real_catalog.md
  - ../../sources/repos/awesome-sim2real.md
original: ../../sources/papers/lc_awesome_sim2real_2303_00001_reward-design-with-language-models.md
authors:
  - "Minae Kwon"
  - "Sang Michael Xie"
  - "Kalesha Bullard"
  - "Dorsa Sadigh"
institutions: [stanford, google-deepmind]
---

# Reward design with language models

**Reward design with language models** 收录于 [AwesomeSim2Real](https://github.com/LongchaoDa/AwesomeSim2Real) **第 083/139** 篇，分组 **Reward / Reward Shaping**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2303.00001v1 作者元数据](https://arxiv.org/abs/2303.00001v1)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2303.00001v1) 中明确匹配的已注册机构：Stanford University、DeepMind。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

LongchaoDa AwesomeSim2Real 收录；分组 Reward / Reward Shaping。 本页是清单索引，细节以原文为准。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 仿真策略迁移到真机 |
| MDP | Markov Decision Process | 状态–动作–转移–奖励形式化 |
| DR | Domain Randomization | 域随机化 |
| FM | Foundation Model | 大模型/基础模型增强迁移 |

## 为什么重要

- LongchaoDa AwesomeSim2Real 收录；分组 Reward / Reward Shaping。 本页是清单索引，细节以原文为准。
- 想横向对照同一分组的其他工作，可以从 [AwesomeSim2Real 技术地图](../overview/lc-awesome-sim2real-technology-map.md) 逐条展开。
- 顺着列表实体 [AwesomeSim2Real](../entities/awesome-sim2real.md) 与站内 Sim2Real 方法/任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
  U["用户给出目标 ρ2\n（若干示例或自然语言描述）"] --> PR
  T["任务描述 ρ1"] --> PR
  EP["RL 回合结果\n(状态, 动作)"] -->|"解析器 f"| P3["回合文本描述 ρ3"]
  P3 --> PR
  Q["问题 ρ4：行为 ρ3 是否满足目标 ρ2？"] --> PR
  PR["拼接成提示 ρ"] --> LLM["LLM 作为代理奖励\n（文中为 text-davinci-002，temperature 0）"]
  LLM -->|"解析器 g：文本输出 → {0,1}"| R["奖励信号"]
  R --> RL["RL 智能体更新权重\n并 rollout 新回合"]
  RL --> EP
```

图依据：论文 §3 Using LLMs as a Reward Signal / Fig.1

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 083/139 |
| 分组 | Reward / Reward Shaping |
| 出处 | 见清单 / 原文 |
| 论文 | <https://arxiv.org/abs/2303.00001> |

## 核心机制（归纳）

### 策展导读要点

LongchaoDa AwesomeSim2Real 收录；分组 Reward / Reward Shaping。 本页是清单索引，细节以原文为准。

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2303.00001) 为准。
- 横向对照请回到 [技术地图](../overview/lc-awesome-sim2real-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/lc-awesome-sim2real-technology-map.md) 的 **Reward / Reward Shaping** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome 列表可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Reward design with language models」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Reward / Reward Shaping**；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **LLM 奖励代理验证：** 使用语言模型作为代理奖励信号前，应先参照 `arXiv:2303.00001` 验证其提示模板对奖励黑客（reward hacking）与环境偏好对齐的敏感性。

## 源码运行时序图

不适用：本页为 `LongchaoDa/AwesomeSim2Real @ 8bad5c3` 策展清单论文索引节点（清单未绑定独立官方代码仓库）；方法设计请阅读 `arXiv:2303.00001` 原文。

## 局限与风险：常见误区

1. 不要把 Awesome 条目的分组标签当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[AwesomeSim2Real](../entities/awesome-sim2real.md)
- 技术地图：[AwesomeSim2Real 技术地图](../overview/lc-awesome-sim2real-technology-map.md)
- 方法/任务：[sim2real.md](../concepts/sim2real.md)、[locomotion.md](../tasks/locomotion.md)
- [Reinforcement Learning (RL, 强化学习)](../methods/reinforcement-learning.md)：了解如何将大语言模型给出的代理奖励接入强化学习策略优化流程。

## 参考来源

- [`sources/papers/lc_awesome_sim2real_2303_00001_reward-design-with-language-models.md`](../../sources/papers/lc_awesome_sim2real_2303_00001_reward-design-with-language-models.md) — 本条目策展摘录
- [`sources/papers/lc_awesome_sim2real_catalog.md`](../../sources/papers/lc_awesome_sim2real_catalog.md) — 列表总表
- [`sources/repos/awesome-sim2real.md`](../../sources/repos/awesome-sim2real.md)
- 论文：<https://arxiv.org/abs/2303.00001>
- [arXiv PDF](https://arxiv.org/pdf/2303.00001)：已通读方法部分（实验与附录以略读为准）：§3 Using LLMs as a reward signal、§4 实验设定（任务与评估指标）

## 推荐继续阅读

- [AwesomeSim2Real 仓库](https://github.com/LongchaoDa/AwesomeSim2Real)
- [原文](https://arxiv.org/abs/2303.00001)
