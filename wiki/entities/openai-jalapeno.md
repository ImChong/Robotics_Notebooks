---
type: entity
project_id: openai-jalapeno
project: https://openai.com/index/jalapeno-first-results/
tags: [openai, ai-inference, chip-design, hardware, serving]
status: complete
updated: 2026-12-25
summary: "OpenAI Jalapeño 定制推理芯片，InferenceX 以标称package TDP归一化比较三种开权重语言模型，作者报告峰值混合TPS/kW提升约1.5–1.9×、最低端到端延迟下降约1.7–3.6×；非机器人策略或商业可购产品。"
related:
  - ../methods/ai-model-serving-inference.md
  - ../methods/coding-agent-verification-loops.md
  - ../concepts/embodied-foundation-model-hardware-codesign.md
  - ./paper-alphachip.md
  - ./article-openai-chip-design-rtl.md
original:
  - ../../sources/blogs/openai_jalapeno_first_results_20260825.md
sources:
  - ../../sources/blogs/openai_jalapeno_first_results_20260825.md
  - ../../sources/blogs/openai_advancing_chip_design_20261118.md
---

# Jalapeño：面向 AI 服务的定制推理芯片

## 一句话定义

以 LLM prefill、逐 token decode 和跨芯片通信为目标，将芯片、内存、互连与服务软件联合设计的 OpenAI 推理加速器；官方第一批硅实测采用 InferenceX，比较吞吐、用户交互速度和能效的操作点。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| TBT | Time Between Tokens | 生成相邻 token 时延 |
| TPS | Tokens per Second | token 吞吐 |
| TDP | Thermal Design Power | 额定芯片封装功耗口径 |
| KV | Key / Value | 自回归注意力缓存 |
| MoE | Mixture of Experts | 混合专家结构 |
| E2E | End-to-End | 完整请求时延 |

## 为什么重要

推理部署中 prefill 通常算力受限，decode 更依赖内存带宽，跨设备传输会影响端到端时延。机器人上层智能也可能依赖服务延迟，但芯片 LLM tokens/s 与控制器 Hz 是不同层级，且需测量尾延迟和本体接口。

## 核心原理

| 项 | 内容 |
|---|---|
| 机构 | 开放人工智能公司（OpenAI） |
| 时间 | 2026-08-25 首批结果官方文章 |
| 产品 | 第一代自研推理加速器，硅 bring-up 作者实测 |
| 工作负载 | GPT-OSS 120B，DeepSeek R1 670B MXFP4，Kimi K2.5 1T MXFP4 |
| 额定功耗 | Jalapeño package TDP 700W；报告所测工作负载持续功耗≤550W |
| 开放边界 | 未见硬件 RTL、driver、sdk 或作者运行包，公开的是报告及图表 |

通过模型状态/KV cache 显式布局、局部张量、显式通信与同步来减少数据移动，允许 prefill/decode 的资源分配随 workload 调整。作者未披露完整芯片微架构参数、内存容量与精确实现。

```mermaid
flowchart LR
  Prompt["请求输入"] --> Prefill["Prefill / 张量计算"]
  Prefill --> KV["局部存放 KV cache"]
  KV --> Decode["Decode / 内存与计算"]
  Decode --> Text["逐 token 响应"]
  Decode --> KV
  Link["显式网络通信与同步"] --> Prefill
  Link --> Decode
  Text --> Measure["TBT / E2E / 混合 TPS / kW"]
```

## 源码运行时序图

不适用：官方未公开 RTL、服务软件、驱动或 benchmark runnable bundle。图为文章公开的逻辑阶段，不是完整数据路径源码。

## 实验与评测

InferenceX nominal 8k/1k、STP 模式，GPT-OSS 基线 GB200 package TDP1200W；DeepSeek R1 与 Kimi 基线 GB300 1400W。作者以各设备公布的 **标称 package TDP** 归一化，不是实际测试整机/机柜功耗。

| 模型 | 峰值 mixed TPS/kW：Jalapeño / 基线 | 最低 E2E | 最小 TBT |
|---|---:|---:|---:|
| GPT-OSS 120B | 85,448 / 44,960（约1.9×） | 1.03 / 1.80s | 0.69 / 1.87ms |
| DeepSeek R1 670B | 19,641 / 11,781（约1.7×） | 1.65 / 5.99s | 1.43 / 5.90ms |
| Kimi K2.5 1T | 18,195 / 11,862（约1.5×） | 1.56 / 5.31s | 1.44 / 5.48ms |

匹配基线系统最快 TBT（535.28/169.41/182.46 tok/s/user）时，作者报告 mixed TPS/kW 分别为22935/427、12258/118、6744/120，增益约53.7/104.3/56.1倍。这是基线在特定最快解码速度处吞吐极低的匹配操作点；不能称峰值性能提升53–104倍。峰值吞吐与最低时延可能对应不同并发操作点。

原网页含12份 Vega-Lite 数据：Kimi 曲线中的一处效率首点18238.64 mixed/kW（peak bar 为18195），最低 E2E 曲线点1.56756s（摘要1.56s）；报告未解释取点，保留源口径，不声称数值完全一致。

## 与其他工作对比

[AlphaChip](./paper-alphachip.md) 是宏布局阶段；[OpenAI RTL 优化](./article-openai-chip-design-rtl.md) 是电路逻辑修改与 PPA 验证阶段；Jalapeño 是最终推理系统实测。1.5–1.8倍是特定 GPT-OSS attention/MoE kernels 的 AI 生成实现增益，不能作为整模型吞吐倍率。文章称设计至 tapeout9个月，并声明预计划年底部署；未有当前交付/量产证据。

## 工程实践

比较推理平台需固定模型、精度、上下文与输出长度、并发/批量、STP 设置、TBT/SLO，分别报告峰值与匹配用户体验下的吞吐，并测实际硬件功耗与端到端 p95/p99。在机器人场景中还需端侧网络延迟、动作 chunk 与实时控制预算，避免把 token 性能直接等同闭环能力。

## 局限与风险

作者报告的多模型硅测试不是独立复现；归一化使用 package TDP，不代表机柜供电效率或实际用户成本。当前没有公众直接可购硬件/可跑软件的证据，且具体芯片内存容量、网络带宽未披露。

## 关联页面

- [AI模型推理与服务](../methods/ai-model-serving-inference.md)
- [Coding Agent 验证闭环](../methods/coding-agent-verification-loops.md)
- [具身基础模型的软硬件共同设计](../concepts/embodied-foundation-model-hardware-codesign.md)
- [AlphaChip 物理布局](./paper-alphachip.md)
- [RTL 优化文章](./article-openai-chip-design-rtl.md)

## 参考来源

- [Jalapeño 正文附录及12张图表核对](../../sources/blogs/openai_jalapeno_first_results_20260825.md)
- [OpenAI RTL 研究文章](../../sources/blogs/openai_advancing_chip_design_20261118.md)

## 推荐继续阅读

- [Jalapeño 原始报告](https://openai.com/index/jalapeno-first-results/)
- [OpenAI 模型辅助芯片设计](https://openai.com/index/advancing-chip-design-with-our-models/)
