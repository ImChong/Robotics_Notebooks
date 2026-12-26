---
type: entity
project_id: cognition-on-graph
title: "Cognition on Graph: Navigating Massive Knowledge Space via Cognitive Cycles and Bidirectional Graph-Text Synergy"
arxiv: "2609.12791"
doi: "10.18653/2026.emnlp-main.1386"
code: https://github.com/zhougengxian/CoG
dataset: https://huggingface.co/datasets/zhougengxian/CoG-Evaluation-Data
tags: [paper, agent, graph-rag, retrieval, reasoning, bupt, zhongguancun-academy, casia, ucas]
status: complete
updated: 2026-12-25
summary: "CoG 将主动计划、图/文双源检索、综合判断与反思恢复组成认知循环，文本发现的实体反向引导图遍历；EMNLP 2026 七项开放域QA作者报告宏平均EM 59.93%，减少访问文档但增加推理延迟，不是机器人控制器。"
related:
  - ../methods/agent-planning-feedback.md
  - ../methods/robot-agent-harness.md
  - ../methods/agent-tool-use-interface.md
  - ./all-in-rag.md
  - ./nvidia-auto-ontology.md
sources:
  - ../../sources/papers/cognition-on-graph-arxiv-2609-12791.md
  - ../../sources/repos/cognition-on-graph.md
original:
  - ../../sources/papers/cognition-on-graph-arxiv-2609-12791.md
---

# Cognition on Graph (CoG)：图与文本双向协同的认知循环

## 一句话定义

让大模型按问题主动规划，在知识图谱和文档间持续取证，并根据检索结果修订计划或回退换路径，直到证据足够或到达预算上限。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| RAG | Retrieval-Augmented Generation | 用外部检索信息辅助生成 |
| KG | Knowledge Graph | 结构化实体、关系、属性 |
| EM | Exact Match | 本文实现允许双向子串，不是严格完全匹配 |
| FAISS | Facebook AI Similarity Search | 向量索引与相似度搜索 |
| QA | Question Answering | 问答任务 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 作者 | Gengxian Zhou、Jian Xu、Zichen Tang、Shiming Xiang、Haihong E、Cheng-Lin Liu |
| 机构 | 北京邮电大学、中关村学院、中国科学院自动化研究所、中国科学院大学 |
| 论文 | [EMNLP 2026 正式版 (31643–31674)](https://aclanthology.org/2026.emnlp-main.1386/) · [arXiv:2609.12791v1](https://arxiv.org/abs/2609.12791v1) |
| 公开资料 | [官方仓](https://github.com/zhougengxian/CoG)（Apache-2.0） · [5,174题评测集](https://huggingface.co/datasets/zhougengxian/CoG-Evaluation-Data) |

## 为什么重要

普通向量检索容易只找最相似文字，图遍历又会沿缺失或过宽的边迷失。CoG 让文本中出现的新实体成为下一轮图检索锚点，图谱实体及其关系也引导精读文档，适合需要多跳证据的技术知识库。对机器人研发 wiki 的启发是将计划、检索、证据与失败记录分离；本研究未验证机器人任务。

## 核心机制

1. **Planning：** 从原问题生成分析、子查询与一一对应的实体锚点，不预先依赖数据集实体标注。仅规划当前立即可执行步骤；默认最大宽度5。代码实际调用两次LLM（先生成再精炼/过滤依赖步骤）。
2. **Exploration：** KG 侧先向量召回 top20 候选，再用上下文歧义消解（允许无匹配）、过滤关系和事实，保留一跳关系及属性。文本侧按实体检索 Wikipedia，根据歧义页/API反馈修正搜索，略读摘要/目录/infobox，选择节、用 top3 chunks 及表格预览提取证据。
3. **Synthesis：** 合并两源信息，输出结构化取证摘要并判断充分、有用但未充分、无用。Notebook 保存找到的事实，候选池保存未展开线索，History记录之前的计划/结果。文本出现的实体可被提拔为后续锚点。
4. **Reflection：** 有用未充分则更新Notebook与计划；无用则读历史诊断失败并换方向或提升候选池线索，Notebook保留。充分时回答；最大轮/模块错误有独立结束与 fallback 路径，不能保证所有答案均由证据支持。

```mermaid
flowchart TD
 Q["原始多跳问题"] --> P["计划：子问题与锚点"]
 P --> K["图谱：实体、关系、事实筛选"]
 P --> W["文本：检索页面、略读、精读与表格"]
 K --> S["综合取证与充分性判断"]
 W --> S
 S --> J{"证据充分性"}
 J -->|充分| A["生成最终答案"]
 J -->|有用未充分| U["更新事实笔记和候选池"]
 J -->|无用| R["回顾历史、回退或换方向"]
 U --> P
 R --> P
 P --> B["最大轮数或模块错误"]
 B --> F["结束分析与fallback"]
```

## 问答评测与检索基线对比

全局 Wikidata/Wikipedia，Qwen3-32B non-thinking、最多4轮；表1总图规模115M/1.7B，附录C实际预处理89.3M实体、823.7M关系边与562M属性边；Wikipedia实时约710万篇/50亿词。

| EM（%） | KGQAGen | CWQ | QALD10 | WebQSP | 2Wiki | AdvHotpot | MusiQue |
|---|---:|---:|---:|---:|---:|---:|---:|
| CoG | 74.70 | 42.87 | 55.26 | 81.75 | 85.20 | 51.95 | 27.80 |
| ToG-2 | 55.61 | 41.41 | 53.45 | 81.89 | 73.00 | 35.71 | 16.20 |
| DoG | 54.77 | 33.11 | 55.86 | 82.38 | 61.20 | 20.13 | 11.40 |

- 七任务宏平均59.93%，五项EM第一；QALD、WebQSP非第一。附录 LLM-judge 61.63%、token-F1 49.87%，平均第一但F1并非每个基准均赢。
- 六任务消融不含WebQSP：完整56.30%、无文本48.38%、无KG49.38%、无文本引导51.36%、无综合52.67%、无反思54.44%、无计划54.59%；无计划的KGQAGen反而78.78%高于原74.70%，不能夸称每个组件在所有任务都提升。
- 表9 六任务跨backbone 另采用 KGQAGen 与 CWQ 各300题抽样及其他完整集，闭源各任务100题；Qwen3-8B 从23.91到50.97（相对+113.2%），不是完整七任务同口径。
- **效率不等于速度：** 平均访问唯一文档 32.5→2.6（作者报约12.4倍少）；表11 CoG 每题中位80.7–285.1秒、14,204–38,876 token，ToG-2 每题42.7–109.7秒。应为工程离线问答/复杂验证，而非实时运动控制。
- 人工审计 EM 正确子样本中 CoG 完全可信推理89.1%，严重错误理由3.6%；错误子样本71.1%归咎外部因素，不能把这些比例外推整套benchmark。

## 工程实践

- 运行入口 `CoG/main.py` 连接 OpenAI-compatible API、多 Wikidata server 和文本嵌入模型，最多4轮，默认 KG top20、Wikipedia with_tables、每节3chunks。代码并非默认两源并发：每对 query/entity 实际先KG后Wiki，此后才综合。
- Redis 负责图邻接查找，向量索引由独立 server 召回；FAISS建索引默认IVFPQ（nlist16384、m32、nbits8），论文约10GB只是索引本身，README建议大图500GB以上存储与RAM。不要在普通台式机直接按全量部署。使用共享Redis时不要误用清库配置。
- HF固定修订的7套主评测共5,174题，4个额外预标注文件用于需要种子节点的基线，不是新题，也不是预处理KG索引。Parquet结构字段经 JSON 编码；代码支持原始JSON。实际验证 QALD 333条原始 JSON SHA等于manifest。许可逐基准不同。
- 17 Python AST 与实际原版解析/EM纯函数 7 断言通过，含错长度、非法状态、双向子串、空答案。没有调用LLM、Redis或全量数据推理，未重现论文问答效果。

## 源码运行时序图

```mermaid
sequenceDiagram
 participant M as main.run_full_workflow
 participant P as plan.workflow
 participant K as kg.workflow
 participant W as wiki.workflow_table
 participant S as think.synthesis
 participant R as think.plan 或 recover
 participant A as answer
 M->>P: 生成并精炼计划
 P-->>M: 分析和配对查询实体
 loop 每轮及每对查询
  M->>K: 实体消歧、关系发现、事实筛选
  K-->>M: 图谱证据
  M->>W: Wikipedia查找、选节、文本及表格分析
  W-->>M: 文本证据
  M->>S: 本轮证据和Notebook
  S-->>M: 摘要及状态
  alt sufficient
    M->>A: 完成回答
  else useful 或 useless
    M->>R: 更新计划或失败恢复
    R-->>M: 新锚点与候选池
  end
 end
 M->>A: 超出轮数或失败时结束/fallback
```

## 结论

CoG 表明检索策略的重要性不止于召回更多文档，而在于建立可纠错的跨模态证据搜索。

- 将事实、候选线索和失败历史分离，依据缺失证据而非静态相似度调整下一跳。
- 用证据链正确性、回答正确性和运行延迟分别验收，不以匹配率替代可信性。
- 对小规模垂直知识库可尝试同类流程，但为时延受约束的系统设置轮数、服务器和fallback边界；不能直接承诺论文效果。

## 局限与工程边界

数据集 EM 实际归一化后双向子串匹配，可误判正确；不能等同严格准确率。在线 Wikipedia 事实变动、模型幻觉、表格计数与实体歧义仍会影响结果。训练免费不代表推理免费，表11的延迟显著高于部分基线。官方项目为开放域 QA，不是人形机器人脑或机器人知识图谱控制器。

## 关联页面

- [规划与执行反馈](../methods/agent-planning-feedback.md) · [机器人 Agent Harness](../methods/robot-agent-harness.md) · [工具使用接口](../methods/agent-tool-use-interface.md)
- [All-in-RAG](all-in-rag.md) · [Auto Ontology](nvidia-auto-ontology.md)
- [Agentic Robotics 学习路线](../../roadmap/depth-agentic-robotics.md)

## 参考来源

- [论文全文核读与正式版核对](../../sources/papers/cognition-on-graph-arxiv-2609-12791.md)
- [源码与评测数据核查](../../sources/repos/cognition-on-graph.md)

## 推荐继续阅读

- [正式论文](https://aclanthology.org/2026.emnlp-main.1386.pdf)
- [官方代码与复现实验说明](https://github.com/zhougengxian/CoG)
