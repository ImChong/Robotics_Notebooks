---
type: entity
status: complete
updated: 2026-12-02
project_id: amazon-ergo
project: https://www.aboutamazon.com/amazon-ergo
tags: [llm, moe, coding-agent, open-weights, amazon, inference]
original: ../../sources/models/amazon-ergo.md
sources:
  - ../../sources/models/amazon-ergo.md
related:
  - ../methods/ai-model-serving-inference.md
  - ../methods/ai-model-compression.md
  - ../methods/coding-agent-verification-loops.md
  - ./paper-telechat-xing4.md
summary: "Amazon Ergo-1.0 是用于软件工程与智能体工作流的开放权重文本 MoE 模型，总参数约 1.1T，每 token 激活约 55B，支持约 100 万 token 上下文。"
---

# Amazon Ergo-1.0 | 亚马逊 Ergo 开放权重编程模型

## 一句话定义

Amazon Frontier Model Research 发布的 Ergo-1.0 是面向编程与长程文本任务的混合专家模型，总参数约 **1.1 万亿**，每个 token 激活约 **550 亿**。它不是视觉模型或机器人控制策略。

## 英文缩写速查

| 缩写 | 英文全称 | 这里指什么 |
|---|---|---|
| MoE | Mixture of Experts | 路由器为每个 token 选择部分专家 |
| BF16 | Brain Floating Point 16 | 官方发布的 16 位权重版本 |
| MXFP4 / MXFP8 | Microscaling Floating Point 4 / 8 | 官方发布的两种低精度权重版本 |
| KV cache | Key–Value Cache | 推理时缓存已处理 token 的键和值 |

## 为什么重要

活跃参数减少的是单个 token 的权重计算，不是整模型的存储量。评估自托管时，应把权重分片、专家通信、KV cache 和并发容量与每 token 算力分开估算。

## 核心机制

官方配置是 64 层解码器，首个块为稠密块；模型卡给出的 MoE 层配置为 256 个路由专家（每 token 选 8 个）及 1 个共享专家。注意力结合局部窗口和全局层，配置中局部窗口为 512、全局层周期为 4。标称上下文是 1,048,576 token，模型卡列出的最大输出是 131,072 token；两者不是可简单相加的独立预算。

```mermaid
flowchart LR
    A["文本输入与会话模板"] --> B["分词并预填充"]
    B --> C["局部与全局注意力"]
    C --> D["MoE 层路由当前 token"]
    D --> E["8 个路由专家与共享专家"]
    E --> F["合并结果并解码下一个 token"]
    F -->|"未结束"| C
```

## 实验与评测

Amazon 模型卡报告 DeepSWE **74.2% pass@1**、FrontierSWE v2 **31.5 分**、Terminal-Bench 4.0 **46.2% pass@1**。同表的 Kimi K3.1 Pro 在 DeepSWE 和 Terminal-Bench 4.0 更高。FMR-Bench AI SWE 的 **65.4% pass@1** 是内部评测，不与公开榜单混算。不同基准的指标不同；分数不代表对本仓库或真机系统的表现。

## 源码运行时序图

**不适用**：该节点对应公司/硬件平台、商业系统、课程大纲、综述文章或基准平台实体，未归档并审计可独立运行的核心源码入口。

## 工程实践

| 官方权重 | 下载体积 |
|---|---:|
| [MXFP4](https://huggingface.co/Amazon-FMR/Ergo) | 626 GB |
| [MXFP8](https://huggingface.co/Amazon-FMR/Ergo-mxfp8) | 1.17 TB |
| [BF16](https://huggingface.co/Amazon-FMR/Ergo-bf16) | 2.22 TB |

托管入口为 [Amazon Bedrock](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-amazon-ergo-1-0.html)；自托管可参考发布方链接的 [vLLM 配方](https://recipes.vllm.ai/Amazon-FMR/Ergo) 与 [SGLang 配方](https://docs.sglang.io/cookbook/autoregressive/Amazon/Ergo)。先预算权重以外的内存和跨卡开销，再在固定硬件上分开测首 token 延迟、持续解码速率和端到端任务用时。Amazon 在 Bedrock 上公布的超过 400 输出 token/s 是其托管服务数据，不是自托管保证。

## 局限与风险

- 这是**开放权重**，不是 Apache/MIT 意义上的开源训练项目。Amazon 自定义许可附带可接受使用及再分发条件；若运营模型即服务且符合许可所述关联方及连续 12 个月合计营收超过 2,000 万美元门槛，须另签协议后才能以该业务形式提供。以[许可原文](https://huggingface.co/Amazon-FMR/Ergo/blob/main/LICENSE.md)为准。
- 当前版本只处理文本。模型卡标明推理强度固定；长上下文上限不代表长任务始终成功，也不替代测试、人工审阅与沙箱隔离。
- 未见官方完整训练代码、训练数据或独立技术报告链接；没有运行模型或核验自托管吞吐。面向机器人时只把它作为工程文本助手评估，不置于实时控制环。

## 结论

Ergo 最值得比较的是编程任务的完成质量与部署成本。55B 是活跃参数口径，规划部署仍须为完整专家权重与长上下文运行开销留空间。

## 关联页面

- [模型服务与推理](../methods/ai-model-serving-inference.md)：确定并发和延迟预算。
- [模型压缩与推理优化](../methods/ai-model-compression.md)：区分量化体积与实际计算性能。
- [编码智能体验证循环](../methods/coding-agent-verification-loops.md)：在实际工程中验证输出再合并。
- [Xing 4 技术报告](./paper-telechat-xing4.md)：另一个公开权重的编程智能体模型案例。

## 参考来源

- [Amazon FMR 官方发布](https://www.aboutamazon.com/amazon-ergo) · [官方模型卡](https://huggingface.co/Amazon-FMR/Ergo) · [一手资料归档](../../sources/models/amazon-ergo.md)

## 推荐继续阅读

先看模型卡和许可，再从 [Bedrock 模型卡](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-amazon-ergo-1-0.html) 与官方自托管配方的差异，决定评测入口。
