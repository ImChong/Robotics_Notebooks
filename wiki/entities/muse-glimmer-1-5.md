---
type: entity
project_id: muse-glimmer-1-5
project: https://research.meta.ai/blog/muse-glimmer-1-5
tags: [llm, multimodal, local-inference, open-weights]
status: complete
updated: 2026-12-21
summary: "Meta 的约 30B 稠密多模态模型；公开 BF16、INT4、NVFP4 和本地运行导出，给助手提供文本生成及工具调用。"
original:
  - ../../sources/models/muse-glimmer-1-5.md
sources:
  - ../../sources/models/muse-glimmer-1-5.md
related:
  - ../methods/ai-model-serving-inference.md
  - ../methods/agent-tool-use-interface.md
  - ./muse-inference.md
---

# Muse Glimmer 1.5：面向本地智能体的多模态模型 / Local Agentic Multimodal Model

## 一句话定义

Muse Glimmer 1.5 是 Meta 发布的约 29.6B 参数稠密模型，接受文字、图像和视频，输出文字及结构化工具调用；具体能接收哪些媒体还取决于运行后端和导出。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| BF16 | Brain Floating Point 16 | 完整精度权重的发布格式 |
| KV | Key–Value | 解码时复用的注意力缓存 |
| SWA | Sliding Window Attention | 只保留局部可见窗口的注意力 |
| QAD | Quantization-Aware Distillation | 训练时考虑量化误差的蒸馏 |

## 为什么重要

把模型放在本地不等于把智能体所有步骤都放在本地。模型产出回答或工具请求；外层负责执行权限、联网、工具结果和后续回合。它可作为本地语言/视觉后端，不是直接输出机器人关节目标的 VLA。

## 核心原理

沿用 1.0 结构，从 Muse Wonder 蒸馏；52 层每四层三个局部、一个全局，局部窗口 2,048，GQA 使用 32 个查询头和 2 个 KV 头。约 1.8B 的视觉编码器处理图像和视频，无音频输入输出。INT4 路径用四位权重及动态八位激活；NVFP4 主要面向 Blackwell。模型卡的低位缓存方案压缩 13 个全局层的 KV，39 个局部层保留半精度。约 2.8B 的 DFlash-2 草稿模型提议多个 token，再由目标模型验证，草稿不是单独拿来代答的同等级模型。

```mermaid
flowchart LR
    A["文字、图片或视频"] --> B["分词与视觉编码"]
    B --> C["Glimmer：局部 / 全局注意力"]
    D["可选 DFlash-2 草稿"] --> C
    C --> E["回答或结构化工具调用"]
    E --> F["外层智能体按权限处理"]
```

## 评测与对比

- Meta 报告 DeepSWE v1.1 为 **74.1**，Glimmer 1.0 为 4.4；113 个任务每项四次，报单次成功率均值，不是四选一命中。OSWorld v2.1 为 **32.1**，108 项、四次尝试、相同 256K 压缩窗口，以完全完成计。
- 并非各项领先：ScreenSpot-Pro 无工具 72.6，低于报告中的 Inkling 2 Mini 76.5；AA-Omniscience 报的是会扣错答分的 **−5.9 净分**，不是准确率。对照使用各模型推荐设置，不是统一推理档位。
- 官方 1M 缓存预算约 **22.1 GiB（INT4）/21.8 GiB（NVFP4）**，另需约 2.5–3.5 GiB 运行及激活缓冲；长上下文能力不等于任意设备都能开满，也不等于引擎默认 1M。

## 工程实践

合集有 BF16、打包 INT4、ModelOpt NVFP4、GGUF、三种匹配的草稿及 ExecuTorch 导出。选文件要按引擎和模态：打包 INT4 不等同于 GGUF，GGUF 视觉还需对应投影文件。官方入门文档将部分上游支持列为参考 PR，应核对实际安装版本。

以官方指南的 GGUF 为例，模型约 **17.4 GB**，选用草稿再加约 **1.9 GB**，尚未包括运行时和 KV 缓存。RTX 3070 8GB 无法把这份官方权重完整放进显存；CPU/GPU 分层是另一条路径，不能套用 5090 吞吐。

## 局限与风险

官方权重标 Apache-2.0，作者同时提供使用政策。开放权重并非完整训练数据和训练过程公开。官方离线演示只证明那次本地配置能运行；联网工具仍可能发请求，工具执行必须受外层约束。本笔记未复现官方推理性能。

## 关联页面

- [muse-inference](./muse-inference.md)：Meta 的独立引擎，负责把导出的模型变成本地 HTTP 服务。
- [模型服务与推理](../methods/ai-model-serving-inference.md)：区分权重尺寸、运行内存和服务延迟。
- [智能体工具接口](../methods/agent-tool-use-interface.md)：区分模型的工具意图与外层实际执行。

## 参考来源

- [Meta 研究博客、评测方法与模型卡归档](../../sources/models/muse-glimmer-1-5.md)

## 推荐继续阅读

先对照模型卡的量化表和官方入门的格式表，再按用途选择下方关联的推理服务，而不是先下载所有权重。
