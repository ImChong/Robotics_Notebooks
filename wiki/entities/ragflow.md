---
type: entity
project_id: ragflow
project: https://ragflow.io/
code: https://github.com/infiniflow/ragflow
status: complete
updated: 2026-12-11
tags: [open-source, rag, information-retrieval, agents, document-parsing]
summary: "RAGFlow 将文档解析、分块、全文与向量检索、重排和带出处的问答组合为可独立部署的上下文服务。"
original:
  - ../../sources/repos/ragflow.md
sources:
  - ../../sources/repos/ragflow.md
related:
  - ../concepts/retrieval-augmented-generation.md
  - ../methods/ai-benchmark-evaluation.md
  - ../methods/agent-tool-use-interface.md
---

# RAGFlow：面向文档与智能体的检索增强生成引擎 | Document Retrieval and Context Infrastructure for Agents

## 一句话定义

RAGFlow 是 Infiniflow 维护的开源检索增强生成引擎。先从文档建立可检查的片段和索引，再为模型或智能体找证据，并在回答中提供可回溯的引用。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| RAG | Retrieval-Augmented Generation | 先检索证据，再据证据生成 |
| OCR | Optical Character Recognition | 从扫描页提取文字 |
| LLM | Large Language Model | 生成答案的语言模型 |
| BM25 | Best Matching 25 | 典型关键词相关性评分 |

## 为什么重要

机械手册、设备说明和验收报告常混有表格、扫描页及跨页内容。与只把 PDF 整页铺进提示词相比，RAGFlow 让开发者分别检查文档怎么拆、证据怎么排，以及回答回链指向哪里。

## 核心机制与流程

```mermaid
flowchart LR
    A["文档与数据集配置"] --> B["文档解析、分块与元数据"]
    B --> C["关键词及向量索引"]
    Q["用户查询"] --> R["按数据集与元数据限制检索范围"]
    C --> R
    R --> K["混合召回与可选重排"]
    K --> G["按上下文预算组织证据"]
    G --> L["语言模型回答与来源回链"]
```

固定 v1.0.0 中，对复杂版面可使用 DeepDoc 解析；检索可配全文与向量权重、相关度阈值、返回数量，并可选择重排模型。索引、召回和回答应分开检查；能返回来源链接不等于解释正确或引用覆盖了全部结论。

### 源码运行时序图

以 v1.0.0 普通知识问答分支为例，不外推到所有 Agent 工作流。

```mermaid
sequenceDiagram
    participant U as 聊天请求
    participant C as ChatPipelineService.AsyncChat
    participant N as nlp.RetrievalService
    participant E as 文档引擎
    participant L as 对话模型
    U->>C: 传入问题、数据集与检索设置
    C->>N: 配置知识参数和嵌入后调用 Retrieval
    N->>E: 检索数据集内的候选片段
    E-->>N: 返回片段与文档信息
    N-->>C: 返回排序后的证据
    C->>L: 构建证据上下文和回答提示
    L-->>C: 生成回答
    C-->>U: 返回回答及配置启用的引用信息
```

## 工程实践

- 用少量已知答案的文档先核对解析质量；设备料号和术语，同时测试关键词及同义表达。保留召回排序、文档跳转与回答引用三份结果。
- 对技术手册加版本、设备型号、语言等元数据。旧版与新版混在同一检索空间时，先分别核对检索范围，再调整权重。
- 实际部署前检查文档引擎、索引容量与模型服务。开源 1.0.0 的 DeepDoc OCR 等处理用 CPU；部署示例中的模型和服务依赖不意味着默认完全离线。

## 局限与风险

本次核对官方文档和固定源码，不是部署验收或准确率基准。扫描件结构、索引缺失、访问范围或模型选择均可能导致有引用却答错。试用时应用合成文档或已授权材料，核对模型服务的数据流向，不把文档拼接或引用当作权限检查。

## 结论

用 RAGFlow 的价值在于让文档解析、召回、上下文与出处能分开检查。工程团队应先用固定证据集测可回溯性，再比较模型或 Agent 配置。

## 关联页面

- [检索增强生成](../concepts/retrieval-augmented-generation.md)
- [AI 基准与评测](../methods/ai-benchmark-evaluation.md) · [Agent 工具接口](../methods/agent-tool-use-interface.md)

## 参考来源

- [RAGFlow 官方源码与 v1.0.0 文档归档](../../sources/repos/ragflow.md)

## 推荐继续阅读

- [官方快速入门](https://ragflow.io/docs) · [官方检索配置](https://ragflow.io/docs/v1.0.0/search_settings)
