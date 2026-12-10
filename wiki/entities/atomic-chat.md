---
type: entity
project_id: atomic-chat
tags: [local-llm, inference-serving, gpu, quantization]
status: complete
updated: 2026-12-10
project: https://atomic.chat/
code: https://github.com/AtomicBot-ai/Atomic-Chat
summary: "Atomic Chat 将本地模型界面与多后端推理服务分开；官方 74 tok/s 是 RTX 4060 Ti 8 GB 上 Qwen4-35B-A3B 特定量化模型的热请求解码，不代表权重全部驻显存。"
original:
  - ../../sources/repos/atomic-chat.md
sources:
  - ../../sources/repos/atomic-chat.md
related:
  - ../methods/ai-model-serving-inference.md
  - ../methods/ai-model-compression.md
---

# Atomic Chat / Atomic Chat 本地模型应用与推理服务

## 一句话定义

Atomic Chat 是本地模型的桌面与移动应用；其独立核心管理模型与后端会话、暴露 OpenAI 兼容 API，真正的张量计算由选中的引擎执行。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| MoE | Mixture of Experts | 每个 token 按路由选择部分专家，不表示其余权重不需要存储 |
| VRAM | Video Random Access Memory | GPU 显存，和主机 RAM、磁盘文件缓存分别计量 |
| TTFT | Time to First Token | 发请求到收到第一个 token 的时间，不包含于表中的解码速度 |
| MTP | Multi-Token Prediction | 用于推测解码的多 token 预测，取决于模型和引擎 |

## 为什么重要

模型装得下、首 token 出得快、生成持续稳定是三个不同问题。这个项目提供了能区分 GPU 专家缓存与主机缓存的官方原始日志，可用于理解小显存工作站上的实际吞吐取舍。维护方：AtomicBot-ai（Atomic Local AI）。

## 核心原理

应用、路由核心与引擎是不同层。核心启动并管理后端，已加载的本地会话按模型 ID 路由；没有已加载模型和指定模型不存在是不同错误。开发者可用桌面应用界面或以 OpenAI 兼容客户端调用默认本机监听的 `/v1/chat/completions`。启用远端提供商则不是同一条纯本地路径。项目的 MLX 与 NVIDIA CUDA 数据应按后端、硬件和模型分别比较。

```mermaid
flowchart LR
    A["客户端请求"] --> B["Atomic Chat Core 选模型与后端"]
    B --> C["本地推理引擎"]
    D["量化权重文件"] --> C
    C --> E["流式 token 和使用量"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant C as API 客户端
    participant P as public/index.ts
    participant F as public/forward.ts
    participant E as 已加载本地模型会话
    C->>P: POST /v1/chat/completions
    P->>F: handlePublicRequest 分发到 serveForward
    F->>F: readModelRequest 与查找本地会话
    F->>E: 转发至该会话的本机端口
    E-->>F: SSE 响应数据
    F-->>C: 流式转发响应
```

这是 [核心源码](https://github.com/AtomicBot-ai/atomic-chat-core/blob/6e5f471685aab9b3810f93a648bd0a219d1c685d/src/server/public/forward.ts) 中已加载本地模型的普通聊天路径，不是 NVIDIA 基准的计时链路。后者直接请求 `strata-poly` 服务。

## 工程实践

官方 2026-12-05 报告比较同一 31.09 GB Qwen4-35B-A3B AD-IQ3_S 文件的 Atomic Engine 与 llama.cpp；原版 Strata 不加载该文件，采用另一种 28.7 GB 量化，不能当作同权重对照。整卡 RTX 4060 Ti 8 GB 的单次热解码为 74 tok/s，进程均值 7.1 GiB VRAM；默认 llama.cpp 为 28 tok/s，MTP 2 配置为 31 tok/s。相对两者约为 2.64× 和 2.39×。同型号受限测试为 66 tok/s；4060 8 GB 整卡为 42 tok/s。未见 RTX 3070 数据。

原始配置用 80-token Tetris 提示，输出上限 512 token，温度 0、关闭思考，每次启动分别请求一次冷与热；表格用首 token 之后的热解码速度。引擎起始将 2,652 / 10,496 个路由专家置于显存，分配 9,711 MiB RAM 存放部分未驻显存专家，其余按需经文件缓存读取。因此 8 GB 是显卡容量，不是整机内存或模型文件大小。结果是维护者单次报告，本次未执行 GPU 测试。

## 局限与风险

没有跨提示或多次重复的置信区间，不能把 Tetris 热请求外推到冷启动、长上下文、任务正确性或机器人闭环时延。对比复现应固定 GGUF、后端版本、上下文长度与软硬件，并分别记录 TTFT、decode tok/s、显存峰值和主机 RSS。

## 关联页面

- [AI 模型推理与服务部署](../methods/ai-model-serving-inference.md)：比较独立测量首 token、解码、并发和尾部延迟的方法。
- [模型压缩](../methods/ai-model-compression.md)：量化格式、权重下载体积和运行时峰值应分开记录。

## 参考来源

- [官方源码、发布说明与基准归档](../../sources/repos/atomic-chat.md)

## 推荐继续阅读

- [Atomic Engine 官方仓库](https://github.com/AtomicBot-ai/atomic-engine)
