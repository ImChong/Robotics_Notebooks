---
type: entity
project_id: smithtune
project: https://www.langchain.com/blog/langsmith-fine-tuning
code: https://github.com/langchain-ai/smithtune
tags: [agent-engineering, langsmith, observability]
status: complete
updated: 2026-12-11
summary: "把经过筛选的轨迹整理成监督示范，委托训练服务微调，再把回放评测上传 LangSmith。"
sources:
  - ../../sources/blogs/langsmith-smithtune-official.md
original:
  - ../../sources/blogs/langsmith-smithtune-official.md
related:
  - ./langsmith.md
  - ../methods/ai-benchmark-evaluation.md
  - ../methods/agent-planning-feedback.md
---

# SmithTune · 从智能体轨迹到监督微调

## 一句话定义

把经过筛选的轨迹整理成监督示范，委托训练服务微调，再把回放评测上传 LangSmith。

## 英文缩写速查

| 缩写 | 全称 | 含义 |
|---|---|---|
| LLM | Large Language Model | 智能体调用或评估所用的语言模型 |
| SDK | Software Development Kit | 记录、访问或处理轨迹的开发接口 |
| PII | Personally Identifiable Information | 在日志中需要最小化或脱敏的个人信息 |

## 为什么重要

训练需要教师当时实际可见的上下文与工具选项，不能直接从末轮消息拼一份答案。

## 核心原理

导出 trajectory，检查工具上下文、数据权利和长度，分开训练与留出数据；评估基座和微调模型重放同一上下文。官方发布支持 Fireworks 与 Baseten；CLI 编排任务，不在本地完成 GPU 训练。

```mermaid
flowchart LR
  A["合规轨迹与人工筛选"] --> B["准备监督示范与留出集"] --> C["审阅训练计划与提交"] --> D["基座和微调模型回放对照"] --> E["人工决定是否发布"]
```

## 工程实践

源码 MIT。发布文的 IssueBench 子集为 Kimi K3 90 对微调后 96，仅是内部样本。先做隐私清理及数据切分，用独立留出任务评估端到端质量，再决定是否发布。

以下时序按固定源码的 CLI 命令分支静态核对，厂商服务未执行。

### 源码运行时序图

```mermaid
sequenceDiagram
  participant U as 审阅者
  participant S as SmithTune CLI
  participant P as 训练提供方
  participant L as LangSmith
  U->>S: 审阅 plan 与准备后的数据
  U->>S: 确认训练
  S->>P: 按 provider 配置提交
  P-->>S: 记录检查点和训练产物
  U->>S: 启动留出集回放评测
  S->>L: 写入对照评估结果
```

## 局限与风险

回放拟合不等同于真实任务成功；训练与评测都可能触发第三方费用，保留人工确认。未运行外部训练或上传数据。

## 关联页面

- [LangSmith 平台](./langsmith.md)
- [AI 模型与智能体基准评测](../methods/ai-benchmark-evaluation.md)
- [智能体规划与反馈执行](../methods/agent-planning-feedback.md)
- [agent-lake](./agent-lake.md)

## 参考来源

- [原文归档](../../sources/blogs/langsmith-smithtune-official.md)

## 推荐继续阅读

- [官方原文](https://www.langchain.com/blog/langsmith-fine-tuning)
