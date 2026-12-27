---
type: entity
project_id: ling-3-3-flash
weights: https://huggingface.co/inclusionAI/Ling-3.3-flash
project: https://huggingface.co/inclusionAI/Ling-3.3-flash
status: complete
updated: 2026-12-27
tags: [foundation-model, multimodal, llm, moe, inference, inclusion-ai, ant-group]
summary: "Ling-3.3-flash 是原生图文视频输入的文本生成 MoE，约560B总参数/25B活跃、63 KDA+9 CSA、1M上下文与公开FP8权重；整套分片约566.68GB。"
original:
  - ../../sources/models/ling-3-3-flash.md
sources:
  - ../../sources/models/ling-3-3-flash.md
related:
  - ../methods/ai-model-serving-inference.md
  - ../methods/agent-tool-use-interface.md
  - ../concepts/mixture-of-experts.md
  - ../concepts/llm-inference-vram-estimation.md
  - ./glm-5-4.md
---

# Ling-3.3-flash：混合 KDA/CSA 的开放权重多模态 MoE

## 一句话定义

包容智能推出文本、图像、视频输入到文本输出的原生多模态混合专家模型，以大规模稀疏专家与混合注意力支持长上下文推理。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| MoE | Mixture of Experts | 每 token 路由少量专家 |
| KDA | Kimi Delta Attention | 线性递归注意力模块 |
| CSA | Compressed Sparse Attention | 压缩稀疏注意力 |
| FP8 | 8-bit Floating Point | 低精度权重和运算格式 |
| TP | Tensor Parallelism | 跨卡拆分张量计算 |
| KV | Key-Value | 自回归推理缓存 |

## 核心信息

| 字段 | 内容 |
|---|---|
| 机构 | 包容智能（Inclusion AI）、蚂蚁集团；TDS 提供方 Ant Intelligence (Hang Zhou) Technology Co., Ltd |
| 模型权重 | [HF固定提交](https://huggingface.co/inclusionAI/Ling-3.3-flash/tree/dc830a57e4d00d675978946b7a48f33115a6af6c)，公开、非 gated |
| 许可 | 模型卡 MIT；其他组件分别核对 |
| 参数 | 作者约560B/25B active；Hub tensor元素统计564.465B（不同口径） |
| 内容 | 53分片 FP8/BF16/F32，566.68GB（527.76GiB）；未下载全量 |
| 发布/披露 | 2026-12-25 训练内容摘要v1.0；1,048,576最大位置 |

## 为什么重要

机器人开发 Agent 可以用多模态基座处理图像、视频日志、代码与文档；但高层视觉语言推理不直接产生安全的关节控制动作。稀疏激活降低每 token 计算，不能按活跃参数估算模型驻留显存。

## 核心原理

72解码层按63 KDA +9 CSA混合（7:1），前4层dense，后续每token从512路由专家选8个，加1共享专家。hidden4096、expert1280、64 attention heads；索引32 heads、压缩比4、topK2048 tokens。源代码 CSA budget 为2048/4=512压缩组。文本token嵌入与视觉编码投影在占位符合并，3D位置编码后进入主干；输出语言概率及缓存，不是机器人控制量。

## 流程总览

```mermaid
flowchart LR
 T["文本 token"] --> F["融合输入嵌入及3D位置"]
 V["图像或视频"] --> E["视觉 backbone 与投影"]
 E --> F
 F --> D["72层混合注意力：63 KDA +9 CSA"]
 D --> M["Dense 或512专家路由8个加共享专家"]
 M --> O["LM head 文本 logits"]
 O --> C["采样与自回归缓存"]
```

## 源码运行时序图

依据固定模型仓 `processing_bailingmm2.py` 和 `modeling_bailing_moe_v3_3.py` 参考实现，不是 SGLang 或 vLLM 内核性能图。

```mermaid
sequenceDiagram
 autonumber
 participant U as Client
 participant P as BailingMM2Processor
 participant M as BailingMoeV3VLForConditionalGeneration
 participant V as BailingMoeV3VLModel
 participant D as Decoder layers
 U->>P: text and image or video
 P-->>M: input IDs, pixels and grids
 M->>V: forward with projector
 V->>V: visual features and placeholder validation
 V->>D: merged embeddings and 3D positions
 D->>D: KDA or CSA attention plus dense or MoE
 D-->>M: hidden state and past cache
 M-->>U: LM head logits and autoregressive text
```

## 评测与工程实践

作者模型卡对比Ling-3.2-flash：AA Intelligence Index30→41、Terminal-Bench-Science19.1→39.0、HLE-Diamond18.5→37.1、AutomationBench64.4→78.7、GDP.pdf24.8→38.0、AA-Omniscience hallucination34.7→20.8。图中 MMMU-Pro81.6、BabyVision92.0、BrowseComp93.0；不代表所有指标领先。SkillsBench及Toolathlon作者修改部分任务，需对齐评测版本、工具和预算。无机器人任务指标。

官方 [SGLang](https://docs.sglang.io/cookbook/autoregressive/InclusionAI/Ling-3.3-flash) 提供8×H200/B200 TP8或4×GB300 TP4，后者单请求1024输入token输出124.9→201.7 token/s（DSpark），不等于动作延迟或所有长上下文吞吐。4卡粗略每卡131.94GiB静态分片量，实际还受缓存/量化/并行影响；25B活跃不表示单卡可运行，RTX3070 8GB远不足官方权重。默认thinking开启，可关闭；模型卡采样参数temperature1/top_p0.95/top_k20。模型依赖远端自定义代码，先审查版本与路径。独立复核6个配置/文件元数据断言和3个Python源码AST语法解析通过；未实际加载权重、模型代码或 GPU serving。

## 局限与风险

开放权重和参考推理代码不等于完整训练工程开源。训练数据公开摘要提供范围（文本>10T tokens、图像1M–1B、视频10k–1M小时）而非可复现数据集。模型卡基准未独立复跑；长上下文容量、驻留内存和实际端到端延迟应分别验收。用于机器人 Agent 时需有明确动作契约、独立安全约束和反馈，与实时控制环分离。

## 关联页面

- [AI 模型服务推理](../methods/ai-model-serving-inference.md)
- [Agent 工具接口](../methods/agent-tool-use-interface.md)
- [MoE](../concepts/mixture-of-experts.md)
- [LLM 显存估算](../concepts/llm-inference-vram-estimation.md)
- [GLM-5.4](./glm-5-4.md)
- [模型架构纵深](../../roadmap/depth-model-architecture.md)

## 参考来源

- [官方模型卡、权重元数据与源码核读](../../sources/models/ling-3-3-flash.md)

## 推荐继续阅读

- [Hugging Face](https://huggingface.co/inclusionAI/Ling-3.3-flash) · [SGLang Cookbook](https://docs.sglang.io/cookbook/autoregressive/InclusionAI/Ling-3.3-flash)
