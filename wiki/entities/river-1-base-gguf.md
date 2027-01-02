---
type: entity
project_id: river-1-base-gguf
code: https://github.com/AtomicBot-ai/llama.cpp/tree/3b92a537b1f8a2fbc4fa476bbc07a5f72a884606/tools/river1
weights: https://huggingface.co/AtomicChat/River-1-Base-GGUF
tags: [llm, moe, quantization, gguf, inference, storage]
status: complete
updated: 2027-01-02
summary: "AtomicChat 独立转换 2.66T River-1 Base，混合精度 GGUF 约 674 GB，专用 Linux CPU runner 用 Maya 按路由读专家；实测 0.612 token/s，top1 一致率 93.45% 仅短窗口。"
original:
  - ../../sources/models/river-1-base-gguf.md
sources:
  - ../../sources/models/river-1-base-gguf.md
  - ../../sources/repos/river-1-maya-runner.md
related:
  - ../methods/ai-model-serving-inference.md
  - ../methods/ai-model-compression.md
  - ./gguf-quant-internals.md
  - ./meta-infer.md
---

# River-1-Base GGUF｜Maya 专家按需读取与超大模型 CPU 推理

[转换模型](https://huggingface.co/AtomicChat/River-1-Base-GGUF) · [River AI 原始权重](https://huggingface.co/riverai-org/River-1-Base) · [专用 runner](https://github.com/AtomicBot-ai/llama.cpp/tree/3b92a537b1f8a2fbc4fa476bbc07a5f72a884606/tools/river1) · [Project Maya](https://github.com/mw00/project-maya)

## 一句话定义

以超低比特混合精度保存 River-1 的数千亿专家参数，以稠密权重常驻内存、路由专家和 Engram 稀疏按需读取换取可部署性，但不等于把 2.66T 参数全部放进 24 GB GPU。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| MoE | Mixture of Experts | 每 token 路由少数专家 |
| GGUF | GPT-Generated Unified Format | 张量文件与元数据容器 |
| RSS | Resident Set Size | 进程驻留内存 |
| KV | Key-Value | 注意力历史缓存 |
| KL | Kullback–Leibler Divergence | 概率分布差异 |
| NLL | Negative Log-Likelihood | 真实下一 token 的负对数似然 |

## 为什么重要

大模型能否运行，必须分别看权重磁盘体积、峰值 RAM、显存、访问带宽、上下文和实际 token/s。“活跃参数少”能减少计算与读取，却不会让所有专家自动装入显存。此实现是资源受限条件下的可运行性实验，不是机器人实时控制方案。

## 核心机制

River-1 原始模型有 62 层（46 层局部滑窗注意力、16 层全局投影 MLA），每层 1,536 路由专家中 top-16、另有两个共享专家。4-stream mHC、门控 RMSNorm 和局部因果卷积结合 layer 1/30 的 Engram 哈希查表；1M 上下文是配置，不是本次实际测过的长度。AtomicChat 转换将专家及 Engram 量化，保留稠密部分混合 BF16/FP32。

```mermaid
flowchart TD
    A["输入 token"] --> B["嵌入与缓存状态"]
    B --> C["注意力与专家路由"]
    C --> D["按路由向 Maya 请求量化专家切片"]
    C --> E["稠密 / shared expert 计算"]
    A --> F["提前读取 Engram 哈希行"]
    D --> G["CPU 专家计算及聚合"]
    E --> G
    F --> B
    G --> H["循环 62 层并 readout"]
    H --> I["greedy 下一 token"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    participant CLI as generate.py / main
    participant Model as model::impl
    participant IO as Maya EgReader
    participant CPU as ggml CPU
    CLI->>Model: decode(token)
    Model->>IO: submit 两处 Engram 行
    loop 每个 block
        Model->>CPU: attention / select
        Model->>IO: bank.submit(gate/up/down)
        Model->>CPU: latent down 和 shared
        IO-->>CPU: 等待选中切片
        CPU-->>Model: routed 聚合 / residual
    end
    Model->>CPU: readout
    CPU-->>CLI: logits / argmax
```

## 工程实践

采用专用 Linux CPU 入口，普通 llama-cli、llama-server、Atomic Chat GUI 不支持该模型的组件布局。原 130 个 GGUF 总计 673,669,849,280 B（627.4 GiB），15 和 4 文件重排只简化管理，不改变专家精度或实质降低读取量。若已下载 130 文件再打包需额外相近空间。原型实测 221 GiB RAM 可见，54.8 GiB 进程 RSS 不含全部页面缓存；RTX 3070 8 GB 并不能据此推断能顺畅部署。CPU 推理路径本身无 CUDA 实现。

## 评测与结果

| 指标 | 作者报告／本地复算 |
|---|---|
| 原始存储 vs 转换 | 5.32 TB vs 673.67 GB |
| 每 token 逻辑专家读取 | 5.010 GB |
| 每步平均实际存储读取 | 2.04 GB（OS 计数器，缓存存在） |
| 90 后续生成步 | 147.07 s，0.612 token/s |
| median/p95、首输入 token | 1.61/2.05 s，70.4 s |
| BF16 下一 token top1 相同 | 1,256/1,344（93.45%，CI 91.59–95.16%） |
| KL、NLL、logit cosine | 0.0667；0.905→0.956；0.9994 |
| 本地测试 | 官方小文件 packer 4/4；未加载权重 |

质量比较在相同输入的 24 个短窗口内计算，不能把 93.5% 当聊天/事实/机器人任务成功率。作者当前公开测速是 12 线程 Xeon CPU，而非截图所声称的 A10 24 GB GPU 推理。

## 对比

- [GGUF 量化内幕](./gguf-quant-internals.md)：格式和量化误差测试，和此案例低比特 expert 实际 serving 相衔接。
- [Meta-Infer](./meta-infer.md)：面向多卡 GPU、通信和长上下文优化；River runner 面向 CPU 和按需 I/O 的不同资源约束，不能横比吞吐。

## 结论

可以通过低比特、稀疏路由和分级存储将极大的基础模型变成可访问的短文本补全实验；代价是首 token 和持续解码很慢、磁盘容量和主存要求仍高。选型必须量测实际服务目标，不能以文件体积或 active parameter 替代。

## 局限与风险

- base checkpoint 非指令微调版本；暂无该 runner 的 CUDA、标准 API、长上下文吞吐或真机策略实测。
- 实验中的量化误差与 CPU/GPU 算术、路由差异共同影响分数；仅 24 短窗，不等于通用模型能力。
- 权重遵守 River Open Model License，区别于其依赖源码许可，§4/§10/§11 条件须单独核对。
- 本地只复算文件元数据、作者测量统计并执行小文件打包测试；未验证 674 GB 权重内容 SHA 或独立复现模型输出。

## 关联页面

- [AI 模型推理部署](../methods/ai-model-serving-inference.md)
- [模型压缩](../methods/ai-model-compression.md)
- [GGUF 量化内幕](./gguf-quant-internals.md)
- [Meta-Infer](./meta-infer.md)

## 推荐继续阅读

- [River-1 原始模型卡与配置](https://huggingface.co/riverai-org/River-1-Base/tree/89ec1a28776df17cd27a4289a83b4ff00e93e298)
- [Project Maya](https://github.com/mw00/project-maya/tree/58ad9406b09306780e809c23f8ec70463f398b73)

## 参考来源

- [转换模型卡与测量归档](../../sources/models/river-1-base-gguf.md)
- [专用 runner 源码归档](../../sources/repos/river-1-maya-runner.md)
