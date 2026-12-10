---
type: entity
project_id: niko1221-strata-inference
project: https://github.com/Niko1221/Strata
code: https://github.com/Niko1221/Strata
tags: [llm, inference, moe, consumer-gpu, local-inference, quantization]
status: complete
updated: 2026-12-08
summary: "Strata 将面向消费级硬件的大模型推理封装为桌面应用和本地 API；特定 MoE 后端通过 GPU 热专家缓存、CPU/RAM 执行和按需 SSD 读取减少显存压力。"
original:
  - ../../sources/repos/niko1221-strata.md
  - ../../sources/sites/stratat-local-inference.md
sources:
  - ../../sources/repos/niko1221-strata.md
  - ../../sources/sites/stratat-local-inference.md
related:
  - ../methods/ai-model-serving-inference.md
  - ../methods/ai-benchmark-evaluation.md
  - ./painode-103-vllm.md
  - ./polystrata-local-inference.md
  - ./linger-simplexai.md
  - ../concepts/agent-memory-and-dreaming.md
---

# Strata: Local LLM Inference on Consumer Hardware · 消费级硬件上的 Strata 本地推理

[官网中文页](https://www.stratat.com/zh)。本页是 Niko1221 的推理引擎，与同名记忆服务器和 STRATA 论文分开。

## 一句话定义

Strata 是开源本地大模型推理工具，提供桌面应用、命令行启动器和兼容常见客户端的本地 API。以 Qwen3.8-Flash-Next 为例，它不是把完整模型塞进显存，而是把不同权重与算子分配给 GPU、CPU、系统内存和磁盘。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| MoE | Mixture of Experts | 每个 token 只调用路由选中的部分专家 |
| MTP | Multi-Token Prediction | 先生成候选 token，再由目标模型验证 |
| KV | Key–Value | 自回归注意力缓存，容量还受上下文与缓存配置影响 |
| TTFT | Time to First Token | 从请求到首字输出的时间，与之后的生成速度分开 |
| HIP | Heterogeneous-Compute Interface for Portability | 项目为适配 AMD GPU 所用后端之一 |

## 为什么重要

低显存能启动不代表低资源成本：权重还会占主机内存和磁盘，一次长请求还有 KV 缓存、运行时和系统开销。对在工控机或开发机上部署语言模型的工程师，Strata 是异构资源分配的案例，不是机器人控制或 VLA 推理框架。

## 核心原理与流程

以仓库对 Qwen3.8-Flash-Next 的说明为例，常用算子与热专家优先驻留 GPU；不在缓存的稀疏专家由 CPU 从 RAM 计算，部分大查找表通过 SSD 按需访问。模型适用时可用内建 MTP 降低生成每个 token 所需的目标模型执行次数。不同模型的切分、草稿与预处理并不必然一致。

```mermaid
flowchart LR
  A["选择受支持的模型包与设备后端"] --> B["读取配置并启动本地服务"]
  B --> C["请求格式化并编码"]
  C --> D["GPU 常驻权重和热专家"]
  C --> E["CPU/RAM 执行其余路由专家"]
  C --> F["需要时按需读取 SSD 表"]
  D --> G["验证草稿或直接采样"]
  E --> G
  F --> G
  G --> H["流式返回文本"]
```

## 源码运行时序图

以下对应 [固定提交](https://github.com/Niko1221/Strata/tree/3f72fa282604d2405e00a73c928c5076bc0c0df0) 中 `terminal/strata_cli/launch/cmd.py`、`terminal/strata_control/runtime.py` 和 `terminal/serve/server.py` 的本地常驻引擎路径（同步核查 `Niko1221/Strata @ 3c18849` 已拆分为 `engine/` C++ 内核与 `app/` 宿主端）。它不描述所有模型及批处理模式。

```mermaid
sequenceDiagram
  participant L as strata launch
  participant R as runtime
  participant S as serve.server
  participant E as StrataEngine
  participant C as 客户端
  L->>R: 解析模型与启动配置
  R->>S: 启动 Python 服务进程
  S->>E: 加载本地引擎与模型
  C->>S: POST /v1/chat/completions
  S->>E: 格式化输入并提交 GEN
  E-->>S: 返回 token 及 DONE
  S-->>C: 解码后流式或整包返回
```

## 工程实践与评测

- [硬件安装矩阵](https://github.com/Niko1221/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/docs/INSTALL.md) 区分 NVIDIA CUDA、AMD HIP、Linux Intel Arc 和 Apple Silicon。Intel Arc 不等于全平台一键安装，macOS 也不等于支持 Intel Mac。RTX 3070 属官方列出的 RTX 30 系列，但 **8 GB 显存不能单独证明某个模型包适合**；还须核对主机内存、磁盘和目标上下文。
- [模型表](https://github.com/Niko1221/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/docs/MODELS.md) 的 Qwen3.8-Flash-Next 原始 Q2_0 包估计模型占用 RAM+VRAM 37.6 GB，不含系统余量。磁盘模型大小与工作内存不能互换；SSD 承担缺失专家时通常更慢。
- 仓内 2026 年 9 月报告在 RTX 5070 12 GB、Ryzen 5 7600、64 GB DDR5 和 Q2_0 下给出 4K 上下文生成约 95 tok/s。只代表该报告设置，不外推到 RTX 3070、其他包、其他后端或长上下文。建议同时记录 TTFT、生成 tok/s、VRAM/RAM 峰值和磁盘读写。

## 局限

多平台的安装入口、可用模型、预处理和性能并不完全一致。MIT 是 Strata 仓库代码的许可，模型权重及部分衍生资产按单独许可证处理。本次核对源码和文档，没有安装桌面应用、下载模型或运行 GPU benchmark。

## 关联页面

- [模型推理与服务](../methods/ai-model-serving-inference.md)：模型执行、服务协议和硬件预算分开选择。
- [AI 评测方法](../methods/ai-benchmark-evaluation.md)：统一模型、平台、上下文和流式指标之后再对比。
- [vLLM](./painode-103-vllm.md)：偏通用服务与吞吐的另一种选型，并非相同优化目标。

- [PolyStrata](./polystrata-local-inference.md)：特定模型复用 Strata；[Linger](./linger-simplexai.md) 属上层代理应用。
- [Agent 记忆与 dreaming](../concepts/agent-memory-and-dreaming.md)：记忆与模型服务是不同的软件层。

## 参考来源

- [官方仓库、技术资料和许可归档](../../sources/repos/niko1221-strata.md)

## 推荐继续阅读

- 优先查官方安装矩阵和模型内存表；确认模型包与本机实际能力后，再读仓库的 [Community Benchmarks](https://github.com/Niko1221/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/docs/COMMUNITY_BENCHMARKS.md)。
