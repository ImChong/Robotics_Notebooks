---
type: entity
status: complete
updated: 2027-01-02
tags: [ai-for-science, scientific-discovery, recursive-self-improvement, sakana-ai, oxford]
project_id: ai-scientist-nature
doi: "10.1038/s41586-026-10265-5"
arxiv: "2606.15497"
venue: Nature 2026
project: https://sakana.ai/ai-scientist-nature/
code: https://github.com/SakanaAI/AI-Scientist-v2
summary: "在固定基础模型上组织文献检索、计算实验搜索和写作，区分自动评审与真实同行评审的证据边界。"
original: ../../sources/papers/ai_scientist_nature_2026.md
sources:
  - ../../sources/papers/ai_scientist_nature_2026.md
related:
  - ../methods/agent-planning-feedback.md
  - ../methods/coding-agent-verification-loops.md
authors:
  - "Yutaro Yamada"
  - "Robert Tjarko Lange"
  - "Cong Lu"
  - "Chris Lu"
  - "Shengran Hu"
  - "Jakob Foerster"
  - "David Ha"
  - "Jeff Clune"
---

# The AI Scientist：迈向 AI 研究的端到端自动化 | Towards End-to-End Automation of AI Research

> 署名核对（2027-01-02）：[arXiv:2606.15497v1 作者元数据](https://arxiv.org/abs/2606.15497v1)；论文标题与本节点或对应原文归档核对一致。机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

The AI Scientist 把机器学习研究的提案、实验、分析、写作和机器评审串起来，迭代的是计算实验的实现与研究稿件，而不是基础模型权重。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| BFTS | Best-First Tree Search | 优先拓展看起来有潜力的实验分支 |
| VLM | Vision-Language Model | 检查图表是否与实验结果一致 |
| IRB | Institutional Review Board | 审查含人类评审参与的实验伦理 |

## 为什么重要

论文不止问能不能自动写作，还测试生成代码能否运行、记录能否支撑图表、自动评审与历史审稿决策有多一致。后一个问题与能否创造可信的新科学结果不是一回事。

## 核心机制

两类模式共享提案、实验、写作与评分，但实验执行不同：有模板模式从已有实现按计划顺序实验；无模板模式为初查、调参、执行研究计划和消融分别建立搜索阶段。并行扩展候选时，运行错误进入日志，能运行的候选还要检查指标和图表；每阶段选出的候选为下一阶段提供起点。重复运行和汇总节点与新方法尝试分开记录。

```mermaid
flowchart LR
    A["研究主题与提案"] --> B["检索文献并筛除重复构想"]
    B --> C["初查与基线"]
    C --> D["超参数搜索"]
    D --> E["执行研究计划"]
    E --> F["消融与重复实验"]
    F --> G["运行记录、指标与图表"]
    G --> H["生成稿件"]
    H --> I["自动评审"]
    H --> J["独立人工核对"]
```

## 实验与评测

| 证据 | 如何解读 |
|---|---|
| ICLR 2025 ICBINB 研讨会盲审：三篇生成稿件中一篇得 6、7、6，平均约 6.33，超过研讨会平均录用门槛 | 作者与主办方预先批准并约定评审后撤回三篇稿件。该研讨会录用率为 70%，不是 ICLR 主会；作者人工复核没有一篇达到主会水平。 |
| Automated Reviewer：旧年份 ICLR 决策的平衡准确率 0.69、F1 为 0.62；2025 年样本的平衡准确率降至 0.66 | 普通准确率与平衡准确率不同。表 1 的 NeurIPS 2021 双组人工一致性基准 F1 为 0.49，但稿件池不同，不能等同同一批稿件的人机审稿能力对比。 |

## 与其他工作对比

[ERA](paper-era-empirical-software.md) 在预先给定的评分函数下优化候选软件；The AI Scientist 还覆盖提案和撰写，因此自动评分既受实验指标局限，也受评价稿件的模型局限。研究稿件看起来完整不能替代实验复现。

## 源码运行时序

官方无模板仓在已给定提案的入口走以下路径。该路径不自动投稿，也不保证生成的实验代码可信。

```mermaid
sequenceDiagram
    participant L as launch_scientist_bfts.py
    participant M as AgentManager 与 ParallelAgent
    participant P as aggregate_plots
    participant W as perform_writeup
    participant R as perform_review
    L->>M: 保存提案和配置后启动分阶段实验
    M-->>L: 实验结果与日志
    L->>P: 汇总现有图表
    opt 启用写作
        L->>W: 提交实验材料与文献线索
        W-->>L: 生成并编译稿件
        opt 稿件存在且启用评审
            L->>R: 输入稿件内容
            R-->>L: 结构化评审
        end
    end
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant L as launch_scientist_bfts.py
    participant E as perform_experiments_bfts (AgentManager + Journal)
    participant P as perform_plotting.py
    participant W as perform_writeup.py
    participant R as perform_llm_review.py / perform_vlm_review.py
    L->>E: 按最优优先树搜索（BFTS）调度代码智能体提出假设并并行跑通实验
    E->>P: 从收敛分支提取指标结果并生成论文图表
    P->>W: 驱动 LaTeX 论文撰写与文献引用整合
    W->>R: 启动多模态同行评审检查实验逻辑、图表一致性和排版缺陷
```
上述时序依据 `SakanaAI/AI-Scientist-v2` 官方仓库 `launch_scientist_bfts.py` 与 `perform_*.py` 全流程管线。

## 工程实践

有模板和无模板版本各有官方仓库。本次只做源码静态核查，未运行需要模型服务的研究流程。Nature 正文报告 Apache-2.0，但当前所核对的 v2 提交 LICENSE 标注 The AI Scientist Source Code License；实际使用以选定提交的许可文本为准。对机器人实验，建议先固定评价数据与重复次数，把稿件里的每个结果追溯到对应的代码、种子和原始日志。

## 结论

The AI Scientist 展示了把科研执行拆成可追踪环节的潜力，但通过一次研讨会评审不等于可靠的新发现。对研究闭环，优先核验指标出处、实验的独立重复性和人工审查边界。

## 参考来源

- [Nature 正式论文和核对归档](../../sources/papers/ai_scientist_nature_2026.md)
- [Sakana AI 发布文](https://sakana.ai/ai-scientist-nature/)

## 关联页面

- [智能体规划与反馈](../methods/agent-planning-feedback.md)
- [编码智能体的验证循环](../methods/coding-agent-verification-loops.md)

## 局限与风险

计算实验可自动重复不代表生成结论可独立复现；文献检索不保证新颖性，稿件与评审可能共享偏差。研讨会只测试三篇稿件，不能据此外推一般发表能力。

## 推荐继续阅读

- [Nature 论文正文和伦理说明](https://pmc.ncbi.nlm.nih.gov/articles/PMC13017497/)
