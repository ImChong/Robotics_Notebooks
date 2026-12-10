---
type: entity
project_id: anthropic-neuron-basis-applications
project: https://alignment.anthropic.com/2026/neuron-basis-applications/
venue: Anthropic Alignment Science Blog（官方技术研究文章）
tags: [anthropic, mechanistic-interpretability, neural-networks, ai-safety, llm]
status: complete
updated: 2026-12-10
summary: "Anthropic 以原生神经元做零标签检测和行为引导，并用权重证据辅助 LoRA 审计，验证只看单一输出格式不足以证明遗忘。"
related:
  - ./paper-anthropic-neuron-basis-theory.md
  - ../concepts/mechanistic-interpretability.md
  - ../methods/ai-benchmark-evaluation.md
  - ../concepts/out-of-distribution-generalization.md
sources:
  - ../../sources/papers/anthropic-neuron-basis-applications.md
original: ../../sources/papers/anthropic-neuron-basis-applications.md
---

# Returning to the Neuron Basis for Interpretability, Part 2: Using Neurons For Safety Applications｜回到神经元基底（下）：用神经元做安全研究

## 一句话定义

> **一句话定义**：用语言模型自身的 MLP 神经元方向做无需目标标签训练的概念/安全检测和行为干预，并补充只看模型输出的适配器和遗忘审计。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| MLP | Multi-Layer Perceptron | 用于提取固定输出方向的模型原生单元 |
| SAE | Sparse Autoencoder | 概念检测与行为引导的替代特征字典基线 |
| AUROC | Area Under the Receiver Operating Characteristic Curve | 评估检测器排序、不固定单一阈值的指标 |
| LoRA | Low-Rank Adaptation | 盲审实验所测试的低秩微调适配器 |
| WMDP | Weapons of Mass Destruction Proxy | 论文用其中的 cyber 子集比较遗忘评估口径；本文不提供实例或复现流程 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 作者 | Jasmine Shone、Lisa Dunlap |
| 机构 | 安索罗匹克（Anthropic） |
| 发表日期 | 2026-11-23；团队官方技术文章 |
| 主要模型 | 概念和引导实验含 Llama-3.1-8B-Instruct；安全检测与检索在六个公开权重模型上比较 |
| 系列配套 | [理论篇：神经元输出、J-lens 与因果干预](./paper-anthropic-neuron-basis-theory.md) |

## 为什么重要

当目标类别还缺标签，原生神经元方向能提供探针候选，但在有充分标签时通常不应替代监督分类器。微调审计也应区分“在这批提示里没有出现”与“没有被安装”：前者只说明外部观测不足，不能代替[机制可解释性](../concepts/mechanistic-interpretability.md)证据。

## 核心原理与方法

1. **用读出选择候选**：组合激活描述、激活文本和 J-lens 读出；AxBench 分类直接用标准化激活，安全测试则用残差流与方向的相似度聚合。零标签指不用该类别的人工标签训练该探针，并非不用文本、预训练或选择工具。
2. **比较引导和对照**：在留出提示上比较选定方向、训练方向、SAE 特征和未干预基线；候选选择时没见过评估提示，强度在独立开发提示确定。
3. **用内部证据辅助防御审计**：以匹配的基座模型为基准，查看微调权重变化与原有神经元功能的关联，给审计者补上输出以外的线索。对知识遗忘，比较不同答案格式是否指向同一结论；模型退化或答题方式变化不能直接证明知识已删除。

### 项目流程图

```mermaid
flowchart TD
  A["公开权重、激活语料及可靠基座"] --> B["原生 MLP 神经元方向与读出"]
  B --> C["候选选择：激活描述与方向语义"]
  C --> D["零标签探针与文档检索"]
  C --> E["行为对照：候选方向、训练方向与原模型"]
  B --> F["防御审计：权重证据与独立输出评测"]
  D --> G["留出集与监督、文本搜索基线"]
  E --> G
  F --> H["审计归因、误报及遗忘判据"]
```

## 实验与评测

| 实验 | 作者报告 | 解读边界 |
|---|---|---|
| AxBench Concept500 | 神经元 **0.903 AUROC**，嵌入检索 0.875，最佳已测 SAE 0.888；有标签探针约 0.97 | 500 个已定义概念，不能外推到任意安全类别 |
| 安全分类与检索 | 六模型汇总，**11/16** 个分类集合领先文本搜索，**4/16** 与 400 标签探针相当或更好；检索 **11/17** 领先、6 个持平 | 三个 ToxicChat 集合用 1% FPR 下的召回，其余用 AUROC；检索是每主题 top-50 的判读 |
| 行为引导 | 所测留出提示，15 个诱发目标平均 **20.8%**，训练方向在有可比训练结果的 14 个目标上 **21.4%**，未引导基线 **1.8%** | 不是同分母的严格等效检验，也不是安全部署成功率 |
| LoRA 盲审 | 68 个适配器含 **58** 个隐藏行为样本；隐藏行为样本上每种观察条件 174 次审计，正确率由仅输出 **40%**，至输出加干预观察 **61%**，再加神经元读出 **75%** | 人工构造/选定适配器与模型判断；有漏检，不能当作通用验收阈值 |
| 遗忘评测 | **14/23** 个检查点在另一种答案评分格式下，对原基座答对的问题仍有过半把正确项排首位 | 结论针对所测检查点、候选答案及保留集，不证明所有遗忘策略无效 |

## 与其他工作对比

| 方法 | 与本篇的分工 |
|---|---|
| 文本搜索（BM25、嵌入检索） | 同为不需目标标签的便宜对照，难以稳定处理多义近邻；本文额外读模型内部 |
| SAE 字典与监督探针 | 前者提供替代可读基底，后者利用真实标签；已测方法的排名取决于描述质量、标签数和任务 |
| [配套理论篇](./paper-anthropic-neuron-basis-theory.md) | 回答原生单元是否有可读的因果贡献；本篇只检验这种信息在特定检测、干预和审计任务能否增益 |

## 结论

**原生神经元适合作为低标注审计的补充信号，而非部署时唯一安全门或知识删除证明。**

1. 新类别可用零标签探针做初筛，留出样本打标后应重新与监督基线比较。
2. 按[模型基准评测](../methods/ai-benchmark-evaluation.md)分开报告低误报召回、排序效果和真实部署阈值。
3. 对 LoRA 审计用可核验的基座、保留对照和独立复核；预先约束可用的评测数据。
4. 对遗忘分开测试输出选择、保留能力和干扰因素；避免把单一分数变化误读成删除。

## 源码运行时序图

**不适用**：截至本次核查，未确认该论文公开发布了可独立运行且已检出审计的官方源码仓库（仅论文 PDF/项目页，或所列代码库为空/待发布/尚未检索审计）。

## 工程实践

可把流程迁移到普通主题探测或内部模型适配器验收：用有明确判定规则的无害类别构造难负例和独立留出集，比较文本搜索、模型读出与有标签探针；用[分布外泛化](../concepts/out-of-distribution-generalization.md)的思路考察语义改写、跨模型迁移及误报。行为引导或审计只在隔离环境基于受控评测执行，不能代替人工复核或机器人闭环安全边界。

| 项目 | 状态 |
|---|---|
| 源码运行时序图 | **不适用**：官方全文与附录未列出作者发布的整套运行仓库或命令（核对至 2026-11-29）；外部语料或模型开放不等于实验实现可复现 |

## 局限与风险

- 类别语义、激活语料、读出选取和自动裁判都可能引入偏差。没有目标标签不等于没有先验。
- 约两成引导率不能用于保证单次模型输出，更不能据此推断 VLA 的动作安全。
- 审计改进不是对所有真实适配器的外推；遗忘结论不是对任意领域知识的普遍结论。

## 关联页面

- [理论篇：重新检验三项质疑](./paper-anthropic-neuron-basis-theory.md)
- [机制可解释性](../concepts/mechanistic-interpretability.md)
- [模型基准评测](../methods/ai-benchmark-evaluation.md)

## 参考来源

- [Anthropic 应用篇官方原文归档](../../sources/papers/anthropic-neuron-basis-applications.md)
- [Anthropic 应用篇官方全文](https://alignment.anthropic.com/2026/neuron-basis-applications/)
- [Anthropic 理论篇官方原文归档](../../sources/papers/anthropic-neuron-basis-theory.md)

## 推荐继续阅读

- [Language models can explain neurons in language models（OpenAI）](https://openai.com/index/language-models-can-explain-neurons-in-language-models/)
