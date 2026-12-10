---
type: entity
tags: [inference, llm-serving, assembly, gguf, gpu, uefi]
status: complete
project_id: llm-asm
project: "https://github.com/alesha-pro/llm.asm/tree/main/00-engine"
code: "https://github.com/alesha-pro/llm.asm"
updated: 2026-12-10
summary: "llm.asm 的 00-engine 用 NASM 搭建主机程序、用手写 GPU SASS 实现推理内核，区分 Linux 静态可执行文件和 UEFI 裸机两条运行路径。"
original: ../../sources/repos/llm-asm-00-engine.md
related:
  - ../methods/ai-model-serving-inference.md
  - ../methods/robot-software-integration.md
  - ../concepts/llm-inference-vram-estimation.md
---

# llm.asm：静态与裸机 GPU 推理引擎（llm.asm 00-engine）

## 一句话定义

`00-engine` 是针对特定模型与 GPU 指令集的低层推理实验：x86-64 NASM 主机程序读取模型、调度手写 GPU 内核，既提供 Linux 静态程序，也提供单独的 UEFI 启动路径。

## 英文缩写速查

| 缩写 | 英文全称 | 本项目含义 |
|---|---|---|
| NASM | Netwide Assembler | x86-64 主机实现及构建工具 |
| SASS | Streaming Assembler | NVIDIA GPU 的机器指令表示 |
| GGUF | GGML Unified Format | 模型元数据与量化权重容器 |
| UEFI | Unified Extensible Firmware Interface | 裸机镜像的固件启动入口 |
| KV cache | Key–Value Cache | 注意力上下文缓存，占用随长度变化 |

## 为什么重要

这个项目展示了**移除通用运行时不等于移除所有依赖**。Linux 静态版不链接 `libcuda.so`，但仍通过 Linux NVIDIA 驱动设备接口访问 GPU；裸机版没有 Linux 或 `nvidia.ko`，仍依赖目标硬件和签名 GPU 固件。不宜把它当通用 OpenAI API 服务器直接替换生产部署栈。

## 核心原理

- **共同路径：** 解析 GGUF、选择匹配的模型后端，将权重与状态分配到 GPU，再执行预填充和逐词元解码。模型支持、量化格式与 GPU 架构必须分别对齐。
- **两套主机栈：** Linux 静态 ELF 对接系统的 GPU 设备接口；UEFI 专用镜像由固件启动，初始化 GPU 固件与设备后才提交 SASS 内核。
- **规划与真实分配：** CLI 的 `inspect`、`vram-plan` 是 CPU 子命令。计划会分别计入常驻权重、KV、混合架构的递归状态及预留；规划中可估多卡切层，不代表在该后端已验证多卡推理。应实测峰值和运行时余量。

```mermaid
flowchart LR
  A["GGUF 元数据与量化权重"] --> B["选择模型后端并规划显存"]
  B --> C["Linux 静态 ELF 加系统驱动"]
  B --> D["UEFI 启动加目标 GPU 固件"]
  C --> E["提交目标 GPU 的 SASS 内核"]
  D --> E
  E --> F["预填充、解码与词元输出"]
```

## 工程实践

### 源码运行时序图

`runtime/cli` 是验证成本最低的入口。下面序列描述公开 Linux CLI 的命令分流，不是裸机启动时序。

```mermaid
sequenceDiagram
  participant U as 用户进程
  participant C as llm-asm 静态 CLI
  participant G as GGUF 模型文件
  participant B as 对应后端
  U->>C: inspect、vram-plan 或运行子命令
  C->>G: 读取元数据与张量目录
  alt 只查看或预算显存
    C-->>U: 返回元数据或容量估计
  else 执行模型
    C->>B: 按架构传递模型路径和参数
    B-->>U: 输出词元
  end
```

在 Linux x86-64 上用 NASM 2.16.01 和 GNU ld 构建了静态 CLI，挑选的 6 项上游 CPU 测试通过，覆盖静态 ELF、GGUF 元数据、上下文/显存预算和模拟后端分流。未下载真实权重、运行 GPU 推理、引导 UEFI 或启动对外服务。

## 评测与边界

| 作者在单张 RTX 3090 上报告的配置 | 读数 | 不能混为一谈 |
|---|---|---|
| Qwen4-35B-A3B，UD-IQ4_XS，加额外 PLE 分片，UEFI | 64K FP16 KV 配置占 22,398 MiB；短上下文解码 145–150 tok/s，12.2K 上下文约 134.8 tok/s | 64K 是显存配置容量，并未报告 64K 下仍跑 150 tok/s |
| Qwen3.5-35B-A3B，Q4_K_M，UEFI | 作者另报 194–226 tok/s | 不同模型与量化格式；不能用这个区间代替 Qwen4 |
| Qwen3.5-35B-A3B，Linux 静态 ELF | pp512 约 5,609.5 tok/s；tg64 224.55 tok/s | pp 是提示预填充，tg 是生成；吞吐不等于交互延迟 |

## 局限与风险

- 公开硬件主证据是 RTX 3090。Ada 的 SM89 为移植脚手架，RTX 5090 标注的验证限 Linux 某个引擎，不能外推为裸机已支持。即使同属 SM86，8 GB 卡也装不下作者约 22 GB 的旗舰配置。
- 仓库才是性能数据来源，没有独立复现。固件与特权部署应和业务网络、机器人实时控制隔离；不拿演示镜像或 LAN 接口替代经过工程审查的生产运行时。

## 关联页面

- [AI 模型服务与推理](../methods/ai-model-serving-inference.md)：分别量预填充、解码、延迟与部署依赖。
- [机器人软件集成](../methods/robot-software-integration.md)：区分模型服务与设备控制进程，避免把推理接口当成实时控制接口。
- [LLM 推理显存估算](../concepts/llm-inference-vram-estimation.md)：拆解模型权重、KV 和运行时余量。

## 参考来源

- [官方代码、运行范围与核对记录](../../sources/repos/llm-asm-00-engine.md)。
- [根 README 硬件口径](https://github.com/alesha-pro/llm.asm/blob/4329d9dd47dbe6484dba1863e0409ae3583f8409/README.md)；[静态 CLI 文档](https://github.com/alesha-pro/llm.asm/blob/4329d9dd47dbe6484dba1863e0409ae3583f8409/00-engine/runtime/cli/README.md)。

## 推荐继续阅读

先从 CPU 下的模型检查和预算入手；比较 GPU 前先对齐模型、量化格式、输入长度、输出长度及同一张卡，再分别报告预填充和生成。
