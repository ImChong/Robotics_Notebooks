---
type: entity
tags: [curated-index, physical-ai, awesome-physical-ai, resource]
status: complete
updated: 2026-12-10
code: https://github.com/ggerganov/llama.cpp
summary: "Quantized LLM inference."
related:
  - ../entities/awesome-physical-ai-aichr.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../methods/vla.md
  - ../concepts/sim2real.md
sources:
  - ../../sources/repos/pai_awesome_resource_099_llama-cpp.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
original: ../../sources/repos/pai_awesome_resource_099_llama-cpp.md
---

# llama.cpp

**llama.cpp** 收录于 awesome-physical-ai（aichr）**第 099/384** 条，分组 **Edge AI & Inference**。本页是 **清单索引**：给出它在清单中的位置与官方入口，细节以官方文档 / 原文为准。

## 一句话定义

Quantized LLM inference.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| PAI | Physical AI | 具身/物理智能策展主题 |
| VLA | Vision-Language-Action | 资源条目常见落点 |
| Sim2Real | Simulation to Real | 部署与迁移对照 |

## 为什么重要

- Quantized LLM inference.
- 想横向对照同一分组的其他工作，可以从 [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md) 逐条展开。
- 两份清单合并去重：同一条目只有这一页，出处见下方「参考来源」。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 099/384 |
| 分组 | Edge AI & Inference |
| 来源清单 | aichr |
| 主链接 | <https://github.com/ggerganov/llama.cpp> |
| 代码/仓库 | <https://github.com/ggerganov/llama.cpp> |

## 核心原理

Quantized LLM inference.

该条目在 Physical AI 清单中的角色是 **resource**，分组 **Edge AI & Inference**。本页只给出清单里的问题设定与入口链接，不转载外部营销页或课程大纲。

这一页的用处是从清单跳到可核对的官方入口；机制细节、API 与版本以官方文档为准。

## 工程实践

| 字段 | 内容 |
|------|------|
| 官方入口 | <https://github.com/ggerganov/llama.cpp> |
| 代码/仓库 | <https://github.com/ggerganov/llama.cpp> |
| 开源核查 | 以项目页 / GitHub 实际链接为准（清单可能滞后） |

使用前先确认链接指向的是官方仓 / 文档，而不是镜像或过期 fork。

## 机制与架构图

```mermaid
flowchart LR
    A["awesome-physical-ai 清单 (aichr 099/384)"] --> B["llama.cpp (Edge AI & Inference)"]
    B --> C["官方仓库 (github.com/ggerganov/llama.cpp)"]
    B --> D["量化 LLM 推理引擎"]
    D --> E["面向边缘推理与端侧部署"]
    E --> F["关联技术方向: VLA 与 Sim2Real"]
```

## 源码运行时序图

依据 `ggerganov/llama.cpp` `tools/cli/main.cpp` 与 `tools/cli/cli.cpp`（及 `cli-context.cpp` / `cli-server.h`），展示 GGML 模型加载与词元生成主循环。

```mermaid
sequenceDiagram
  autonumber
  participant CLI as "llama-cli (tools/cli/main.cpp)"
  participant Ctx as "cli_context (cli-context.cpp)"
  participant Llama as "libllama / ggml (GGUF Weights)"
  participant User as "终端 / 客户端"
  CLI->>Ctx: 解析 CLI 参数并加载 GGUF 模型与上下文大小
  Ctx->>Llama: 初始化 KV cache 与 CPU/CUDA/Metal 计算后端
  loop 对话提示与自回归采样
    User->>CLI: 输入 Prompt 文本并编码为 Token
    CLI->>Llama: llama_decode() 执行 Prefill 与逐词元采样解码
    Llama-->>User: 流式输出解码文本直至 EOS
  end
```

## 局限与风险

- 不要把 Awesome 摘要当成完整方法证明或合规结论。
- 同名 GitHub 仓（natnew vs aichr）条目链接可能不同；以本页主链接与技术地图为准。
- 清单中的实验室 / 硬件 / 人物条目偶发链到错误 org，复现或引用前先打开官方页核对。

## 关联页面

- [awesome-physical-ai（natnew）](../entities/awesome-physical-ai-natnew.md)
- [awesome-physical-ai（aichr）](../entities/awesome-physical-ai-aichr.md)
- [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md)
- [Physical AI 策展清单对比](../comparisons/awesome-physical-ai-curated-lists.md)

- [AI 模型压缩与推理优化](../methods/ai-model-compression.md)：对照量化与质量验证。
- [AI 模型推理与服务部署](../methods/ai-model-serving-inference.md)：了解运行时接口、资源与性能。

## 参考来源

- [`sources/repos/pai_awesome_resource_099_llama-cpp.md`](../../sources/repos/pai_awesome_resource_099_llama-cpp.md) — 本条目策展摘录
- [`sources/repos/awesome-physical-ai-union-catalog.md`](../../sources/repos/awesome-physical-ai-union-catalog.md) — 双清单并集目录
- [sources/repos/awesome-physical-ai-natnew.md](../../sources/repos/awesome-physical-ai-natnew.md)
- [sources/repos/awesome-physical-ai-aichr.md](../../sources/repos/awesome-physical-ai-aichr.md)
- 主链接：<https://github.com/ggerganov/llama.cpp>

## 推荐继续阅读

- [natnew/awesome-physical-ai](https://github.com/natnew/awesome-physical-ai)
- [aichr/awesome-physical-ai](https://github.com/aichr/awesome-physical-ai)
- [原文 / 官方入口](https://github.com/ggerganov/llama.cpp)
