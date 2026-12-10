---
type: entity
project_id: huggingface-transformers
title: "Hugging Face Transformers | 预训练模型定义、训练与推理框架"
project: https://huggingface.co/docs/transformers/index
code: https://github.com/huggingface/transformers
tags: [huggingface, deep-learning, inference, multimodal]
status: complete
updated: 2026-12-06
summary: "面向文本、视觉、音频和多模态任务的模型定义框架，提供任务相关 Auto 类、预处理、Pipeline 推理和 Trainer 训练入口。"
original:
  - ../../sources/repos/huggingface-transformers.md
sources:
  - ../../sources/repos/huggingface-transformers.md
related:
  - ../concepts/trainer.md
  - ../methods/ai-model-serving-inference.md
  - ../methods/vla.md
  - ./paper-transformer-transformer.md
---

# Hugging Face Transformers | 预训练模型定义、训练与推理框架

## 一句话定义

Transformers 把模型架构、任务头和输入处理组织成可复用的 PyTorch 接口，用同一模型定义加载权重、做推理或微调。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| API | Application Programming Interface | 本文指模型加载、生成和训练接口 |
| VLM | Vision-Language Model | 接收图像与文字并输出与模型任务匹配的结果 |
| VLA | Vision-Language-Action Model | 除理解观测外，还要定义可执行的动作输出 |
| KV | Key and Value | 自回归模型可缓存的注意力键和值 |

## 为什么重要

框架适合先做一个透明的参考实现：确认模型权重与输入输出能对上，再评估是否改用服务引擎。它不是 Attention Is All You Need 论文、Hugging Face Hub 本身，也不是一个自带权重的单模型。

| 项目 | 内容 |
|---|---|
| 机构 | 拥抱脸（Hugging Face） |
| 核对版本 | v5.26.0，2026-12-04；上游代码为 Apache-2.0 |
| 应用范围 | 文本、图像、音频、视频、多模态；具体输入输出依模型及任务类而定 |

## 核心机制

1. 模型配置描述结构，`AutoModelForCausalLM` 等任务类按配置映射到具体实现并加载检查点。基础模型和带任务头的模型不是同一个接口。
2. 文本通常由 tokenizer 处理；图文模型可用 `AutoProcessor` 同时处理聊天模板、文字和视觉输入。模板和前处理也应随检查点固定版本。
3. `Pipeline` 把预处理、设备放置、模型执行、结果后处理组合起来；遇到自定义输入或诊断输出，需要下沉到 processor 和模型 API。
4. [Trainer](../concepts/trainer.md) 接收模型、训练参数、数据和 collator；collator 把样本组装成批，模型与数据仍须定义适合任务的标签与损失。它不替代机器人采样器、环境复位或控制循环。

```mermaid
flowchart LR
    A["本地目录或 Hub 固定版本"] --> B["配置与检查点"]
    A --> C["Tokenizer 或 Processor"]
    B --> D["Auto 类选择模型和任务头"]
    E["原始输入"] --> C
    C --> F["任务输入张量"]
    D --> G["Pipeline 或显式模型调用"]
    F --> G
    G --> H["生成或任务输出及后处理"]
    F --> I["Collator 组批"]
    D --> J["Trainer 训练与评估"]
    I --> J
```

## 源码运行时序图

以下只描述 v5.26.0 内置文本生成 Pipeline 的单样本路径。分割、音频和视频任务不一定调用 `generate`。

```mermaid
sequenceDiagram
    participant U as 调用方
    participant P as TextGenerationPipeline
    participant T as Tokenizer
    participant M as 模型
    U->>P: 传入字符串或聊天消息
    P->>T: 编码文本或应用聊天模板
    T-->>P: input_ids 与可选 attention_mask
    P->>P: 将模型输入移动到推理设备
    P->>M: generate（输入张量与生成参数）
    M-->>P: 生成序列
    P->>T: 解码
    T-->>P: 文本
    P-->>U: 按任务契约返回生成结果
```

## 工程实践

- 作为机器人高层 VLM 的参考运行时，先保存模型仓库 revision、Transformers 版本、processor、dtype、设备、生成参数和固定输入，验收输出形状与语义。图文生成示例说明如何得到文本或模型专用输出，不能把它直接当关节目标。
- 测速度时区分前处理、首 token、后续生成、后处理和网络开销；与 vLLM、SGLang 等服务引擎比较时，固定检查点、精度、并发、输入及输出长度。支持同一个模型定义不表示运行时行为完全一致。
- 如用于控制相关流程，独立验收坐标系、单位、动作范围和结果时效。高层推理不应替代实时低层回路。优先使用库内模型实现和固定版本，避免运行未经审阅的模型仓库自定义代码。

## 局限与风险

框架许可不代表各模型权重、训练数据或外部依赖许可一致；缓存、设备映射及量化效果依实现而异。本次核查是源码和文档对照，没有实跑模型、训练或机器人。

## 关联页面

- [Trainer（训练器）](../concepts/trainer.md) — 对照单机 SFT Trainer 与具身/分布式 RL 栈的边界
- [AI 模型推理与服务部署](../methods/ai-model-serving-inference.md)
- [视觉语言动作模型](../methods/vla.md)
- [Transformer 原论文](./paper-transformer-transformer.md)

## 参考来源

- [官方 README、版本化文档及源码归档](../../sources/repos/huggingface-transformers.md)

## 推荐继续阅读

- [v5.26.0 Quickstart](https://huggingface.co/docs/transformers/v5.26.0/en/quicktour)
- [v5.26.0 图文生成指南](https://huggingface.co/docs/transformers/v5.26.0/en/tasks/image_text_to_text)
