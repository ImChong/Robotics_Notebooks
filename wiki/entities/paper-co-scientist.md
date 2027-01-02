---
type: entity
project_id: co-scientist
arxiv: "2502.18864"
doi: "10.1038/s41586-026-10644-y"
venue: Nature
status: complete
updated: 2027-01-02
tags: [paper, ai-auto-research, multi-agent, google, test-time-compute]
summary: "用异步分工与候选锦标赛改进科研假设，区别内部排序、盲评与独立实验三类证据。"
original: ../../sources/papers/co_scientist_nature_10644_y.md
sources:
  - ../../sources/papers/co_scientist_nature_10644_y.md
related:
  - ../methods/agent-planning-feedback.md
  - ../methods/embodied-agent-benchmarking.md
  - ../concepts/ai-auto-research.md
  - ./paper-robin-scientific-discovery.md
authors:
  - "Juraj Gottweis"
  - "Wei-Hung Weng"
  - "Alexander Daryin"
  - "Tao Tu"
  - "Petar Sirkovic"
  - "Artiom Myaskovsky"
  - "Grzegorz Glowaty"
  - "Felix Weissenberger"
  - "Alessio Orlandi"
  - "Dan Popovici"
  - "Anil Palepu"
  - "Keran Rong"
  - "Ryutaro Tanno"
  - "Khaled Saab"
  - "Fan Zhang"
  - "Jacob Blum"
  - "Andrew Carroll"
  - "Kavita Kulkarni"
  - "Nenad Tomasev"
  - "Dina Zverinski"
  - "Ivor Rendulic"
  - "Elahe Vedadi"
  - "Florian Hasler"
  - "Luka Rimanic"
  - "Marina Boia"
  - "Ivan Budiselic"
  - "Ben Feinstein"
  - "Mathias Bellaiche"
  - "Tom Sheffer"
  - "Jan Freyberg"
  - "Jeremy Ratcliff"
  - "Ottavia Bertolli"
  - "Katherine Chou"
  - "Avinatan Hassidim"
  - "Burak Gokturk"
  - "Amin Vahdat"
  - "Yuan Guan"
  - "Vikram Dhillon"
  - "Eeshit Dhaval Vaishnav"
  - "Byron Lee"
  - "Tiago R D Costa"
  - "José R Penadés"
  - "Gary Peltz"
  - "Yossi Matias"
  - "James Manyika"
  - "Demis Hassabis"
  - "Yunhan Xu"
  - "Pushmeet Kohli"
  - "Annalisa Pawlosky"
  - "Alan Karthikesalingam"
  - "Vivek Natarajan"
---

# Co-Scientist：用多智能体提升科研假设质量 | Accelerating scientific discovery with Co-Scientist

> 署名核对（2027-01-02）：[arXiv:2502.18864v2 作者元数据](https://arxiv.org/abs/2502.18864v2)；论文标题与本节点或对应原文归档核对一致。机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

Co-Scientist 把研究者的目标交给异步协作的 Gemini 智能体，通过候选、批评、成对比较和继续修订，向科学家提供可审查的候选假设。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| LLM | Large Language Model | 承担生成、批评、排序等语言任务的模型 |
| TTC | Test-Time Compute | 推理期间用于扩展候选数和比较轮次的计算预算 |
| AI | Artificial Intelligence | 此处指辅助研究者的系统，不是独立实验主体 |

## 为什么重要

系统改变的是同一目标下的候选假设、排序和反馈；论文并未表明每次迭代更新 Gemini 权重。值得借鉴的是如何用额外推理预算改进候选，以及如何判断候选是否真的变好。

## 核心机制

研究者给定问题、限制和初始想法。Supervisor 通过异步任务队列安排 Generation、Reflection、Ranking、Evolution、Proximity 与 Meta-review：前两者生成并核对候选，Ranking 作成对比较，Evolution 扩展有价值的思路，Proximity 辅助识别相关或相近候选，Meta-review 汇总共性和反馈。输出供研究者检查与决定是否验证。

```mermaid
flowchart LR
    U["研究目标与约束"] --> S["监督器与异步队列"]
    S --> G["生成候选"]
    G --> R["文献证据与批评"]
    R --> K["成对比较与候选排序"]
    K --> E["修订与相似性检查"]
    E --> R
    K --> M["汇总证据及局限"]
    M --> H["研究者审查与独立验证"]
```

## 实验与评测

| 证据层级 | 正刊图 2 与正文报告 | 不支持的推论 |
|---|---|---|
| 内部自动评价 | 203 个目标按生成时间分十段；最优候选与前十候选平均 Elo 在后段提高。 | 并非 203 个目标全部获得实证验证；系统内分数上涨不是成功率。 |
| 与替代方案比较 | 15 个专家选题中，同一自动裁判比较该系统、其他模型与专家候选；另对 11 个开放问题做独立专家盲评。 | 自动裁判与盲评的样本和目标不同，不能合并为一个分数。 |
| 独立实验 | 论文在选定医学研究案例中报告体外验证，也讨论外推限制。 | 体外结果不等于人群疗效；不能替代伦理审查与独立复核。 |

## 与其他工作对比

[Robin](paper-robin-scientific-discovery.md) 将研究者提交的实测数据及分析结果接回下一轮建议。Co-Scientist 更突出候选集合中的成对选择和修订；二者不能用各自的自动评分直接比较。设计[智能体规划与反馈](../methods/agent-planning-feedback.md)时，可把候选排序和验收证据设成两个接口。

## 源码运行时序图

**不适用**：截至本次核查，未确认该论文公开发布了可独立运行且已检出审计的官方源码仓库（仅论文 PDF/项目页，或所列代码库为空/待发布/尚未检索审计）。

## 工程实践

在机器人研发中，可把这一思路限于安全的离线设计审查，例如比较不同仿真回归方案。记录每轮候选、支持引用、反例及计算预算；另用未参与排序的固定回归集检验改动，不让负责生成候选的模型成为唯一验收者。可对照[具身智能体基准评测](../methods/embodied-agent-benchmarking.md)。

## 局限与风险

成对自动判断可能偏向看上去完整的答案，增加预算也可能放大共同误判。论文归档中的完整源代码未公开，因此无可核对的官方源码运行时序；研究访问不等于公开实现。

## 结论

Elo 可以节省人工筛选时间，不能为研究发现本身背书。
- 报告计算预算、候选质量与独立验证各自的结果。
- 把同裁判离线比较和专家盲评明确分列。
- 安全、可复现和可验证性由独立检查决定，不由自动排名决定。

## 关联页面

- [AI 自动科研](../concepts/ai-auto-research.md)
- [智能体规划与反馈](../methods/agent-planning-feedback.md)
- [具身智能体基准评测](../methods/embodied-agent-benchmarking.md)

## 参考来源

- [正刊原文及预印本身份归档](../../sources/papers/co_scientist_nature_10644_y.md)

## 推荐继续阅读

- [Nature 正刊图 2 与评估定义](https://www.nature.com/articles/s41586-026-10644-y#Fig2)
