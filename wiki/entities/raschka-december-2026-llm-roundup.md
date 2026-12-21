---
type: entity
project_id: raschka-december-2026-llm-roundup
project: https://magazine.sebastianraschka.com/p/roundup-looped-transformers-qwen4
tags: [article, llm, language-model, transformer, inference, benchmarking]
status: complete
updated: 2026-12-20
summary: "Raschka 的 12 月月报：对照循环 Transformer 的计算代价、Qwen4 的本地内存开销，以及 Harness 与开放权重榜单的评测口径。"
original:
  - ../../sources/blogs/raschka-december-2026-llm-roundup.md
sources:
  - ../../sources/blogs/raschka-december-2026-llm-roundup.md
related:
  - ./qwen4-35b-a3b.md
  - ./inkling-2-mini.md
  - ./amazon-ergo.md
  - ./deepseek-harness.md
  - ../methods/ai-model-serving-inference.md
  - ../methods/coding-agent-verification-loops.md
---

# 12 月 LLM 研究月报：循环 Transformer、Qwen4 与开放权重差距 / Looped Transformers, Qwen4 on the DGX Spark, and the Open-Weight Gap

## 一句话定义

Raschka 把开放权重架构、DGX Spark 单机测试和第三方榜单放在一起，说明模型的权重规模、每步计算和做完整任务的成本需要分开看。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| MoE | Mixture of Experts | 每个 token 只走部分专家，但部署仍要考虑权重驻留 |
| QSA | Qwen Sparse Attention | 在索引挑选出的 KV 范围内做注意力 |
| TTFT | Time to First Token | 首 token 延迟，不能用稳态生成速度替代 |
| CoT | Chain of Thought | 外显推理文本，不等于模型内部重复计算 |

## 为什么重要

做上层语义智能体选型时，榜单答案、生成速度与闭环完成时间是三种指标。文章用十月架构图说明注意力正在混搭：稀疏选取减少参与计算的历史位置，而循环状态减少历史存储；它们对精确检索的代价并不一样。作者也对照了预训练损失与后训练后的榜单分数；前者是下一 token 的预测指标，不能直接读成任务成功率。

## 核心原理

| 例子 | 读法 |
|---|---|
| [Qwen4](./qwen4-35b-a3b.md) | 作者在 DGX Spark、Q4_K_M、8K 上下文下测得约 55 token/s，对比稠密 Qwen3.8-27B 的 11.5；峰值 RAM 反而更高。让 n-gram 表按需加载，在另一组实验峰值省 10.9 GiB，代价是 512/4096 token 提示分别约慢 5%/3.5%。 |
| [Inkling 2 Mini](./inkling-2-mini.md) | 研究检查点循环 1/2/3 遍时分别约 14.7/20.6/26.4 ms 每 token，新增每遍约 5.8–5.9 ms；不是每多一遍就能获得固定任务收益，也不要用 tok/s 的绝对差值比较边际计算成本。 |
| 开放权重差距 | 以 AA Progress Index v1 对齐开放权重首发日与此前同分闭源模型公开日期。Kimi K3.1 Pro 发权重时的 64 天与截至 12 月 16 日的 106 天是不同口径，不是模型能力在倒退。 |
| DeepSeek 与 Kimi | 原文将 DeepSeek 在 Claude Code 的两项成绩代入 AA 原权重，估算 40.64 → 43.85；是跨设置重算，不是同 Harness 验证。原生 Harness 榜得约 48.99 对 48.64，但它不含最常触顶的 Terminal-Bench-Science。 |

其他笔记讨论 [Amazon Ergo](./amazon-ergo.md) 的常见滑窗与分组查询组合、架构方法在中美欧之间的引用、学习编程基本功以及本地模型内存估算。文章对专有模型是否靠循环获得推理收益的猜测不视为架构披露。

```mermaid
flowchart LR
    A["固定模型版本与硬件"] --> B["分别测首词延迟、解码和峰值内存"]
    A --> C["固定任务、工具接口和上下文策略"]
    C --> D["记录成功率、重试、时间与费用"]
    B --> E["判断是否适合实际工作流"]
    D --> E
```

## 工程实践

[模型服务与推理](../methods/ai-model-serving-inference.md)先独立测短/长提示、冷/热运行，再做[带验证的编码工作流](../methods/coding-agent-verification-loops.md)完成率对比。做 Harness 的单因素实验时只切换上下文压缩，保留同模型、同任务与预算，并单列超长失败。选择各自原生 Harness 则回答的是哪套组合更实用，不是哪个裸模型更强。

## 局限与风险

作者的两组 DGX Spark 实验各自有特定的模型、量化、引擎和提示长度，不是 RTX 3070 或机器人控制上的结果。开放权重不等于公开训练数据；榜单时间差也不是安全性、延迟或部署质量的度量。月报没有独立运行代码；模型接口另见实体页。

## 关联页面

- [DeepSeek Harness](./deepseek-harness.md)：理解压缩上下文怎样改变长任务评测。
- [中美大模型架构谱系](./raschka-us-china-llm-architecture-lineage.md)：是另一篇文章，公开阅读范围另行登记。

## 参考来源

- [原文归档、核读范围与一手材料](../../sources/blogs/raschka-december-2026-llm-roundup.md)

## 推荐继续阅读

- [Qwen4 模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- [Thinking Machines 的可变循环权重](https://huggingface.co/thinkingmachines/TML-d24-varloop-research)
