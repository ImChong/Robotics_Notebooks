---
type: entity
project_id: qwen4-35b-a3b
project: https://huggingface.co/Qwen/Qwen4-35B-A3B
weights: https://huggingface.co/Qwen/Qwen4-35B-A3B
tags: [foundation-model, multimodal, llm, moe, inference]
status: complete
updated: 2026-12-20
summary: "Qwen4-35B-A3B 用 Gated DeltaNet 与稀疏注意力交替组织 40 层，主干 35B/激活 3B 不包含 20B n-gram 嵌入与 2B MTP。"
original:
  - ../../sources/models/qwen4-35b-a3b.md
sources:
  - ../../sources/models/qwen4-35b-a3b.md
related:
  - ./raschka-december-2026-llm-roundup.md
  - ../methods/ai-model-serving-inference.md
  - ../methods/vla.md
---

# Qwen4-35B-A3B：混合注意力开放权重模型 / Qwen4-35B-A3B Hybrid-Attention Model

## 一句话定义

Qwen4-35B-A3B 是带视觉编码器的因果语言模型，用递归式线性注意力承载大部分层，以周期性稀疏注意力补充对历史位置的访问。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| QSA | Qwen Sparse Attention | 用索引器选择计算范围 |
| MoE | Mixture of Experts | 每 token 走 8 个路由专家与 1 个共享专家 |
| MTP | Multi-Token Prediction | 多 token 预测模块，与主模型分开计数 |

## 为什么重要

35B 是语言模型主干规模，约 3B 是主干激活口径。官方另列 20B n-gram 嵌入与 2B MTP；不能用 3B 去估算整套权重占用、SSD 读取量或内存带宽。

## 核心原理

40 层分成十组，每组三层 Gated DeltaNet 加一层 QSA，每层接 MoE。二元/三元 n-gram 表在第二层使用。官方标称原生上下文 1,048,576 token，QSA 预算 512 块或 2048 token；上下文上限不是每层对百万 token 做密集注意力，也不是任意机器上的实测容量。

```mermaid
flowchart LR
    A["文字 token 与可选视觉特征"] --> B["40 层混合主干"]
    C["第二层 n-gram 嵌入"] --> B
    B --> D["主模型输出分布"]
    D --> E["采样输出文本"]
```

## 工程实践

下面按官方模型卡的流式 Chat Completions 例子整理接口时序，不是本次复现实测。

```mermaid
sequenceDiagram
    participant C as 客户端
    participant S as 推理服务
    participant M as Qwen4
    C->>S: 发送消息和推理级别
    S->>M: 对文本和可选媒体预处理后推理
    loop 流式生成
        M-->>S: 生成片段
        S-->>C: 返回 reasoning 或 content
    end
    C->>C: 汇总助手消息与用量
```

[部署时](../methods/ai-model-serving-inference.md)锁定模型版本、分词器和后端；兼容 Jinja 模板与参考分词器可能生成不同的 token ID。分别记录首词延迟、生成速度、冷/热峰值 RAM，再决定 n-gram 是否按需加载。做[机器人 VLA](../methods/vla.md)时不能把这套图文到文本的接口当作动作头。

## 局限与风险

公开后训练权重不等于完整训练流水线。DGX Spark 的统一内存和 SSD 结果不能直接外推为桌面卡 VRAM 或控制闭环时延。

## 关联页面

- [Raschka 月报](./raschka-december-2026-llm-roundup.md)：第三方跑分、内存与评测限制。

## 参考来源

- [官方发布归档](../../sources/models/qwen4-35b-a3b.md)

## 推荐继续阅读

- [模型卡与本地部署入口](https://huggingface.co/Qwen/Qwen4-35B-A3B)
