---
type: entity
tags: [paper, curated-index, awesome-sim2real, longchao-sim2real]
status: complete
updated: 2027-01-02
arxiv: "2302.14838"
venue: "Advances in Neural Information Processing Systems"
summary: "LongchaoDa AwesomeSim2Real 收录；分组 Reward / LLM-Based Reward Design。 本页是清单索引，细节以原文为准。"
related:
  - ../entities/awesome-sim2real.md
  - ../overview/lc-awesome-sim2real-technology-map.md
  - ../concepts/sim2real.md
  - ../methods/reinforcement-learning.md
  - ../tasks/locomotion.md
  - ../tasks/manipulation.md
sources:
  - ../../sources/papers/lc_awesome_sim2real_2302_14838_evoprompting-language-models-for-code-le.md
  - ../../sources/papers/lc_awesome_sim2real_catalog.md
  - ../../sources/repos/awesome-sim2real.md
original: ../../sources/papers/lc_awesome_sim2real_2302_14838_evoprompting-language-models-for-code-le.md
authors:
  - "Angelica Chen"
  - "David M. Dohan"
  - "David R. So"
institutions: [nyu, openai]
---

# EvoPrompting

**EvoPrompting: language models for code-level neural architecture search** 收录于 [AwesomeSim2Real](https://github.com/LongchaoDa/AwesomeSim2Real) **第 080/139** 篇，分组 **Reward / LLM-Based Reward Design**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2302.14838v3 作者元数据](https://arxiv.org/abs/2302.14838v3)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2302.14838v3) 中明确匹配的已注册机构：New York University、OpenAI。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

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
  INIT["初始化\n全局种群 G = 空\n当前种群 P = 若干精心设计的种子架构并评估"] --> CM
  subgraph ROUND["每一轮进化（共 T 轮）"]
    CM["CrossMut\n从 P 均匀抽 k 个样例（代码 + 指标）\n构造 few-shot 提示，目标指标：\n参数量约为父代最小值的 90%、准确率约为最大值的 102%"] --> GEN["LM πθ 每个提示采样 n 个子代\n（混合温度采样）"]
    GEN --> FE["FilterAndEval\n训练子代架构，取最低验证误差\n误差超过阈值 α 的丢弃\n适应度 = -(模型大小 × 验证误差)"]
    FE --> UG["子代并入全局种群 G"]
    UG --> SEL["GetTop：从 G 取适应度最高的 p 个作为下一轮 P\n（选出后不再重复作父代）"]
    UG --> PT["Prompt-tuning：用未被选为父代的子代\n更新 LM 软提示 θ(t+1)"]
    SEL --> CM
    PT --> GEN
  end
  ROUND --> OUT["返回 G 中适应度最高的 p 个架构"]
```

图依据：论文 §3.2–3.3 / Algorithm 1–3

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 080/139 |
| 分组 | Reward / LLM-Based Reward Design |
| 出处 | Advances in Neural Information Processing Systems |
| 论文 | <https://arxiv.org/abs/2302.14838> |

## 核心机制（归纳）

### 策展导读要点

LongchaoDa AwesomeSim2Real 收录；分组 Reward / LLM-Based Reward Design。 本页是清单索引，细节以原文为准。

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2302.14838) 为准。
- 横向对照请回到 [技术地图](../overview/lc-awesome-sim2real-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/lc-awesome-sim2real-technology-map.md) 的 **Reward / LLM-Based Reward Design** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome 列表可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「EvoPrompting」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Reward / LLM-Based Reward Design**；本页不自行推导新结论。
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
- [遗传编程（Genetic Programming, GP）](../methods/genetic-programming.md)：对照以程序代码为进化个体并按适应度迭代搜索结构的相关遗传编程范式。

## 参考来源

- [`sources/papers/lc_awesome_sim2real_2302_14838_evoprompting-language-models-for-code-le.md`](../../sources/papers/lc_awesome_sim2real_2302_14838_evoprompting-language-models-for-code-le.md) — 本条目策展摘录
- [`sources/papers/lc_awesome_sim2real_catalog.md`](../../sources/papers/lc_awesome_sim2real_catalog.md) — 列表总表
- [`sources/repos/awesome-sim2real.md`](../../sources/repos/awesome-sim2real.md)
- 论文：<https://arxiv.org/abs/2302.14838>
- [arXiv PDF](https://arxiv.org/pdf/2302.14838)：已通读方法部分（实验与附录以略读为准）：§1 引言（略）、§3 EvoPrompting 方法（3.1–3.3，Algorithm 1–3）、§4 实验设定开头

## 推荐继续阅读

- [AwesomeSim2Real 仓库](https://github.com/LongchaoDa/AwesomeSim2Real)
- [原文](https://arxiv.org/abs/2302.14838)
