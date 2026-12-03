---
type: entity
project_id: sldagent-scaling-laws
arxiv: "2507.21184"
venue: ICLR 2026
project: https://linhaowei1.github.io/scaling_law_discovery/index.html
code: https://github.com/linhaowei1/SLD
status: complete
updated: 2026-12-03
summary: "SLDBench 用保留的实验规模评估经验公式外推；SLDAgent 联合改写公式与参数拟合方法，不更新底模。"
tags: [paper, agent, scaling-laws, pku, stanford]
original:
  - ../../sources/papers/sldagent_arxiv_2507_21184.md
sources:
  - ../../sources/papers/sldagent_arxiv_2507_21184.md
  - ../../sources/repos/linhaowei1-sld.md
related:
  - ../methods/coding-agent-verification-loops.md
  - ../methods/rlcr-collective-inference-time-scaling.md
  - ../concepts/embodied-scaling-laws.md
---

# SLDAgent：语言模型能发现缩放定律吗？ | Can Language Models Discover Scaling Laws?

## 一句话定义

SLDAgent 在固定的一手实验记录上搜索经验公式与配套的参数拟合程序；SLDBench 用保留的更大模型、数据规模或其他未见设置测外推。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| SLD | Scaling Law Discovery | 发现描述规模与结果关系的经验公式 |
| MoE | Mixture of Experts | 以专家数等变量协同描述性能的模型族 |
| SFT | Supervised Fine-Tuning | 用标注目标进行监督微调 |
| NMSE | Normalized Mean Squared Error | 归一化均方误差；需与最终外推指标区分 |

## 为什么重要

拟合已见训练记录容易被样本结构或公式自由度误导。把高规模条件保留到最后，能看候选是否预测新增计算预算下的结果。这里被保留下来的是可重复评测的规律候选，不是底座模型学会自我改写。

## 核心机制与流程

八项任务来自 5,000 多条公开实验记录，包括词表、后训练规模、数据混合、专家数、重复数据、学习率与批量等。表达式定义特征到预测的映射，优化子程序估计表达式参数。搜索在可见数据上评估候选；保存最优候选后再测外推数据，避免把保留数据表现当作选代信号。

```mermaid
flowchart LR
    A["见过的训练记录与种子公式"] --> B["候选池：表达式与拟合子程序"]
    B --> C["模型提出子程序改进"]
    C --> D["在可见数据拟合并计算分数"]
    D --> B
    B --> E["预算耗尽后冻结入选程序"]
    E --> F["保留设置外推评分"]
    G["未见的实验条件"] --> F
```

## 源码运行时序图

以下以固定并经审阅的公式为输入，核对公开仓库的最终评分路径，不要求启动外部模型或执行其生成的代码。

```mermaid
sequenceDiagram
    participant U as 已审阅公式
    participant E as evaluator.py
    participant D as data_loader.py
    participant P as 拟合及公式函数
    U->>E: 提交固定公式与对应任务
    E->>D: 读取 train 拆分并按组整理
    E->>P: 使用可见数据拟合各组参数
    E->>D: 读取 test 拆分并按组整理
    E->>P: 用已拟合参数预测保留数据
    E-->>U: 返回 R²、NMSE 等评分
```

## 实验与评测

| 结果 | 口径与边界 |
|---|---|
| 平均外推 R²：0.748 vs. 人工 0.517 | 表 2 的 GPT-5 SLDAgent 配置；五次运行平均。Parallel 同为 1.000，其余七项超过人工参考；不是八项全部严格胜出。 |
| U 形任务 R²：−0.305 vs. 人工 −1.000 | 相对更好仍为负，绝对上没有超过均值预测基线，不能从总体均值推出都可靠。 |
| 预训练超参验证的相对损失差 0.067% | §4.4 特定实验中，将拟合的损失面用于选择学习率和批量，验证损失与所用实验参考最优点比较，并非跨模型保证。 |

## 与其他工作对比

[具身缩放定律](../concepts/embodied-scaling-laws.md) 关注机器人的数据和部署规模；SLDBench 主要用语言模型实验记录评估公式发现。可迁移的是外推测试方法，不是某条拟合公式或机器人的实证收益。

## 工程实践

优先冻结外推分组再做拟合。候选搜索和最终验证分别记账，保留均值等简单基线、逐组覆盖和折外误差；对出现负 R² 的任务报告失败而非只汇报均值。评测固定、经审阅的公式更便于审计；不要把工具的超时机制当作执行隔离。

## 局限与风险

任务由公开研究数据派生，不能排除底座预训练时见过相近公式。变量预先指定，无法据此证明可以发现新观测变量或未知科学因果关系。后续主动发现版与本篇的固定历史数据设定不同。代码入口已静态核对，未执行模型优化或复跑实验。

## 结论

该结果支持在固定变量和数据预算下，用模型生成更能外推的公式候选；可靠性仍取决于保留集口径、逐项失败和真实新实验验证，而非单次搜索的最高分。

## 关联页面

- [编码智能体验证闭环](../methods/coding-agent-verification-loops.md)
- [推理时扩展](../methods/rlcr-collective-inference-time-scaling.md)
- [具身缩放定律](../concepts/embodied-scaling-laws.md)

## 参考来源

- [论文一手资料归档](../../sources/papers/sldagent_arxiv_2507_21184.md)
- [公开实现核对](../../sources/repos/linhaowei1-sld.md)

## 推荐继续阅读

- [SLDBench 官方项目与榜单](https://linhaowei1.github.io/scaling_law_discovery/index.html)
