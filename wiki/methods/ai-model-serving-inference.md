---
type: method
tags: [ai, inference, serving]
status: complete
updated: 2027-01-01
summary: "将训练好的模型接入推理运行时或服务，并评估延迟、吞吐和资源使用。"
sources:
  - ../../sources/sites/method-ai-model-serving-inference-primary-20261126.md
  - ../../sources/blogs/wechat_llm_inference_vram_estimation_2026-10-01.md
original:
  - ../../sources/sites/method-ai-model-serving-inference-primary-20261126.md
related:
  - ../entities/river-1-base-gguf.md
  - ../entities/paper-specwm.md
  - ../entities/paper-tracer.md
  - ../entities/ling-3-3-flash.md
  - ../entities/openai-jalapeno.md
  - ../entities/embodiedrt.md
  - ../entities/huggingface-transformers.md
  - ./ai-model-compression.md
  - ../concepts/control-inference-frequency-decoupling.md
  - ../concepts/vision-backbones.md
---

# AI Model Inference and Serving · AI 模型推理与服务部署

## 一句话定义

把模型和前后处理作为受控服务运行，明确接口、并发、队列及延迟预算。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| SLO | Service Level Objective | 表述例如尾延迟与错误率目标 |
| API | Application Programming Interface | 约束请求字段、结果和错误 |
| CPU | Central Processing Unit | 预处理或后处理可能受其限制 |

## 为什么重要

设备计算延迟不是端到端延迟。线上请求还经历预处理、排队、传输和后处理；若只优化模型内核，可能遗漏队列造成的控制或交互超时。

## 主要技术路线（核心机制）

无状态请求可在最大等待内凑批；跨请求更新状态的序列必须正确路由并隔离。分别观测排队与计算时间，并将最大队列与过期行为纳入配置；请求结束时核对模型版本及输出 schema。

```mermaid
flowchart LR
  N0["校验请求和模型版本"]
  N1["前处理并按限额入队"]
  N2["选择受后端支持的批处理"]
  N3["执行模型和后处理"]
  N4["记录端到端指标"]
  N0 --> N1
  N1 --> N2
  N2 --> N3
  N3 --> N4
```

## 工程实践

用单请求建立基线，再用代表性的峰值流量做并发扫描，同时记录吞吐、p95/p99、超时、内存与质量。若视频观测已过期，则由机器人端独立守护拒绝使用该结果，不让远端排队进入高频控制回路。

以 [Agnes 的 SGLang 专用化报告](../entities/paper-agnes-inference-framework-specialization.md) 为例，同样的客户端并发下，服务允许同时执行的请求数从 8 增到 16；吞吐和首 token 改善需要另做固定预算消融才能归因。

[Xing 4 技术报告](../entities/paper-telechat-xing4.md) 则把 KV 压缩、历史访问稀疏化和跨层索引复用分开评估。其 256K 预填充结果来自硬件仿真；部署公开的 Xing4.1-Preview 时，仍需按具体后端核对缓存、并发和延迟预算。

[Amazon Ergo-1.0](../entities/amazon-ergo.md) 的 55B 活跃参数与 MXFP4 权重下载 626 GB 是两个口径；自托管预算不能只按活跃参数算，还需留出缓存、并发和通信开销。

[Nex-N3-266B-Base](../entities/nex-n3-266b-base.md) 把长上下文、总参数和活跃参数的规格一并公布，但权重仍待发布，可作为区分计算规模与存储预算的规格案例。

[LightningMoBA](../entities/paper-lightningmoba.md) 是长上下文预填充优化的例子：区分稀疏路由与 CSC、完整注意力设备路径、完整生成循环三个计时口径，不能用其中任一替代线上尾延迟。

[MiniMax-M4](../entities/paper-minimax-m4.md) 展示了提前筛选稀疏 KV 块和 SSD 异步预取如何配合。报告将每用户输出速度与每芯片聚合吞吐分别计量；跨模型、跨设备的结果不能替代同条件容量测试。

[Hugging Face Transformers](../entities/huggingface-transformers.md) 可作核对模型定义、处理器和任务输出的参考实现。迁移到专用服务引擎时，先核对检查点、模板和生成参数，再比较尾延迟与吞吐。

[Meta-Infer](../entities/meta-infer.md) 在 PCIe SM120 多卡上比较同根会话并发与满足全部 SLO 的最大聚合吞吐；量化通信、KV 布局和 P/D 调度共同影响服务结果，不把 CPU 启动预览当作 GPU 性能复现。

[SpecWM](../entities/paper-specwm.md) 在流式视频推理中用目标速度场验稿并修正，以 8 GPU 重叠 draft/target 对比单模型 4 GPU 的生成循环取得 1.63× wall-clock speedup。评估时须区分缓存回滚/重提、端到端输出时延和预留 GPU·s，不能由去噪次数直接推断等资源吞吐。

## 局限与风险

最大吞吐配置未必符合尾延迟目标。网络抖动、批形状不匹配和显存峰值均需单独评估；无法接受超时的实时环应本地独立运行，不能用服务 p50 宣称闭环时序保障。

## 关联页面

- [River-1-Base GGUF](../entities/river-1-base-gguf.md) — 巨型 MoE 的 CPU/SSD 按需读权重案例，区分磁盘、RAM、逻辑读与实际吞吐。

- [SpecWM：验稿与修正复用](../entities/paper-specwm.md) — 门控、异步抢跑与提交历史的版本一致性。

- [LocalMaxxer](../entities/localmaxxer.md) — GPU/CPU/SSD 分层 MoE 与近似专家、速度和质量权衡。

- [Ling-3.3-flash](../entities/ling-3-3-flash.md)：FP8多模态560B/25B活跃，实际分片约566.68GB；按完整权重和缓存估算多卡资源。

- [Jalapeño 首批推理硅结果](../entities/openai-jalapeno.md)：峰值吞吐、匹配 TBT 的操作点与标称 package TDP 归一化示例；区分实测电表功耗、每用户 token 速度和 aggregate throughput。

- [EmbodiedRT](../entities/embodiedrt.md)：Rust 静态队列、watchdog 和数值门控，Jetson Thor 模型 benchmark 不等于真机硬实时。
- [AutoKernel DeepSeek-V4.1-Flash 4P4D](../entities/autokernel-deepseek-v41-flash-4p4d.md)：单机八卡的预填充/解码分离，严格流式 SLO goodput 与每卡聚合吞吐的计量边界。

- [DeltaSR](../entities/paper-deltasr.md)：以视频超分为例，区分理论事件算量、单模型延迟与编解码之后的端到端吞吐。

- [NVIDIA Triton Inference Server](../entities/nvidia-triton-inference-server.md)：调度与实际后端执行的边界，以及队列和客户端尾延迟的拆分。

- [机器人低延迟推理与 GPU 排障速查](../queries/robot-inference-deployment-profiling.md)：从推理选型到 Batch=1、系统时间线与内核排障。

- [Strata](../entities/niko-strata-local-inference.md)：在消费级硬件上用 GPU、CPU、RAM 与 SSD 共享大模型推理资源的工程实例。

- [llm.asm 00-engine](../entities/llm-asm.md)：对照 Linux 静态推理与 UEFI 裸机的依赖、显存预算和吞吐口径。

- [Lumine 2：实时游戏推理服务](../entities/paper-lumine2-2612-02332.md)：对照动作轮次、推理轮次和同机运行的资源竞争，案例不代表真机性能。

- [模型压缩与推理优化](ai-model-compression.md)
- [控制与推理频率解耦](../concepts/control-inference-frequency-decoupling.md)
- [视觉骨干](../concepts/vision-backbones.md)

- [TRACER](../entities/paper-tracer.md)：世界模型量化的历史K/V敏感度加权校准，缓存存储精度保持不变。

## 参考来源

- [NVIDIA Triton Inference Server：Batchers 核读归档](../../sources/sites/method-ai-model-serving-inference-primary-20261126.md)
- [原页面关联资料](../../sources/blogs/wechat_llm_inference_vram_estimation_2026-10-01.md)

## 推荐继续阅读

- [NVIDIA Triton Inference Server：Batchers](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/batcher.html)

本地生成式服务案例：[Atomic Chat](../entities/atomic-chat.md) 区分客户端、模型路由核心与推理进程；热解码吞吐不能替代首 token 延迟，模型体积也不能直接视为显存占用。
