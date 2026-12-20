---
type: entity
project_id: muse-inference
code: https://github.com/meta-models/muse-inference
repository_owner: meta-models
tags: [repo, local-inference, llm, model-serving]
status: complete
updated: 2026-12-21
summary: "Meta 的 Muse 本地推理引擎，选择匹配硬件的 ExecuTorch 导出，以原生 worker 推理并提供兼容 OpenAI 的本地 HTTP 接口。"
original:
  - ../../sources/repos/muse-inference.md
sources:
  - ../../sources/repos/muse-inference.md
related:
  - ../methods/ai-model-serving-inference.md
  - ../methods/agent-tool-use-interface.md
  - ./muse-glimmer-1-5.md
---

# muse-inference：Muse 模型的本地推理服务 / Local Inference Engine for Muse Models

## 一句话定义

muse-inference 下载适合设备的 Muse 导出，启动原生推理 worker，并给应用提供本机 HTTP 接口；它不是模型权重，也不替客户端决定或执行工具。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| CLI | Command-Line Interface | 选择制品和启动进程 |
| HTTP | Hypertext Transfer Protocol | 应用与本地推理服务之间的接口 |
| ASGI | Asynchronous Server Gateway Interface | Python 服务与服务器之间的接口 |
| ROCm | Radeon Open Compute | AMD Linux 运行栈 |

## 为什么重要

模型、原生运行时和客户端可分开更换。同一个后端可以接浏览器聊天、Python 或编程智能体；原生进程运行模型，外层仍掌握文件访问、联网和工具调用权限。

## 核心原理

`pull` 从模型目录选择设备、类型和模态，下载并记住匹配的导出；`serve` 使用本地路径或最近成功下载项，在默认回环地址 127.0.0.1:8000 启动 HTTP 服务。服务由 Uvicorn 驱动，源码把 tokenizer、模板和模型参数交给原生 worker。载入 .pte 或 .ptn 取决于安装的后端；不能把 safetensors 或 GGUF 改扩展名直接使用。DFlash、KV 存储、并发和前缀缓存可配置。仓库默认上下文 131,072，目录入口或显式配置可覆盖。

```mermaid
flowchart LR
    A["本机硬件及模态"] --> B["pull 选定并缓存导出"]
    B --> C["serve 解析模型及配置"]
    C --> D["本地 HTTP + 原生 worker"]
    D --> E["应用读取回答或工具调用"]
```

```mermaid
sequenceDiagram
    participant A as Python 或智能体
    participant S as 本地 HTTP 服务
    participant W as 原生 worker
    A->>S: 发现模型，提交 chat completions
    S->>S: 处理消息模板与模型参数
    S->>W: 预填充并解码
    W-->>S: 生成 token
    S-->>A: 回答或工具调用结构
    Note over A: 工具执行及审批仍由客户端负责
```

## 工程实践

- 上游 README 的 CUDA 路径要求 x86-64 Linux、glibc 2.34+、支持 CUDA 13.2 的驱动；源码编译另需对应工具链。Apple Silicon 路径要求 macOS 26.2+，AMD 官方说明使用专门发行 wheel 与 ROCm 10.0。设备、导出、驱动和包版本须一起锁定。
- Apple Silicon 和 CUDA 默认拉取纯文字版本；图片需对应 vision 导出。源码另有特定 MLX 视频制品入口，不能推断所有图像变体都支持视频。先用模型列表和短文本验通，再单独核对图片或视频的能力。
- 默认无须云端 API key，但安装与下载需要制品可达；连接的客户端工具可能联网。不把无鉴权的服务直接暴露到外网，也不让推理回复直接驱动不可逆操作。

## 局限与风险

看得到 Python 接口和源码不等于有硬件性能实测。只检查指定提交的代码路径，未下载大模型或启动原生 worker。官方吞吐是 batch=1 的特定硬件结果，解码使用草稿模型，不能直接当作长会话、多并发或 8GB 消费卡吞吐。

## 关联页面

- [Muse Glimmer 1.5](./muse-glimmer-1-5.md)：区分权重和运行服务。
- [模型服务与推理](../methods/ai-model-serving-inference.md)：对照预填充、解码和显存预算。
- [智能体工具接口](../methods/agent-tool-use-interface.md)：对照结构化调用边界。

## 参考来源

- [官方仓库与源码核对记录](../../sources/repos/muse-inference.md)

## 推荐继续阅读

先看 README 的安装矩阵和模型选择，再用同一版本的配置文档核对默认上下文和并发；不必先装整套智能体。
