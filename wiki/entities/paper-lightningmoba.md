---
type: entity
project_id: lightningmoba
arxiv: "2611.26268"
code: https://github.com/Tencent/LightningMoBA
tags: [paper, sparse-attention, inference, llm, cuda, gpu]
status: complete
updated: 2026-12-03
summary: "用动态块选择、按 KV 列组织任务与 Hopper 流水线协同加速长上下文稀疏预填充。"
related:
  - ../methods/ai-model-serving-inference.md
  - ../methods/ai-model-compression.md
  - ./paper-2205-14135-flashattention.md
  - ./paper-agnes-inference-framework-specialization.md
original:
  - ../../sources/papers/lightningmoba-arxiv-2611-26268.md
sources:
  - ../../sources/papers/lightningmoba-arxiv-2611-26268.md
  - ../../sources/repos/lightningmoba.md
---

# LightningMoBA：动态路由、KV 优先执行与运行时流水线｜Accelerating Mixture of Block Attention via Dynamic Routing, KV-Centric Execution and Runtime Pipelining

## 一句话定义

腾讯优图 LightningMoBA 将按行固定 Top-K 换成相对阈值，再按 KV 块聚合并拆分工作，在 Hopper 上重叠 KV 搬运、查询收集与注意力计算。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| MoBA | Mixture of Block Attention | 从长上下文选取键值块进行注意力计算 |
| KV | Key and Value | 同一键值块可被多个查询复用 |
| CSC | Compressed Sparse Column | 按列存储每个 KV 块对应的查询 |
| CSR | Compressed Sparse Row | 反向索引每个查询所选的块 |
| LSE | Log-Sum-Exp | 用于按正确权重合并局部 softmax |
| TP | Tensor Parallelism | 论文主生成评测用 8 路张量并行 |

## 为什么重要

少算注意力不保证更快：筛块、索引、跨任务重读和负载不均可能吞掉收益。它优化的是长上下文的预填充计算和数据移动；与 [模型压缩](../methods/ai-model-compression.md) 中减少权重位宽的量化不同，不能把生成循环加速当成 [线上推理服务](../methods/ai-model-serving-inference.md) 尾延迟或机器人控制周期的缩短。

## 核心原理

1. **路由：** 每个 Q 头对均值池化的 K 块打分；相对阈值在缩放分数域比较块得分与行最大值加 `log(alpha)`，因果约束下另保留起始块和局部窗口。查询间所选块数可不同；校准平均块数并不会使各行成为固定 Top-K。
2. **调度：** CSC 以查询头和 KV 块分列，把同列查询交给共享驻留 KV 的任务；高扇出列拆成有上界的工作项，避免大列拖尾。路由预算与任务切分参数解耦。
3. **流水与合并：** Hopper 将规则 KV 搬运、不规则 Q gather 与 Tensor Core 计算重叠，先得到局部输出及 LSE，再用反向 Q-CSR 按查询合并。对已选择 token 计算的是标准 softmax；这是相对所选子集的合并，不是恢复全稠密注意力。

### 流程总览

```mermaid
flowchart LR
  kv["K/V 张量"] --> pooled["K 按块均值池化"]
  q["Q 张量"] --> route["因果相对阈值和保留块"]
  pooled --> route
  route --> meta["CSC 与 Q-CSR"]
  meta --> split["按 KV 列及扇出分派工作"]
  split --> pipe["SM90：搬运、收集 Q、计算"]
  kv --> pipe
  q --> pipe
  pipe --> merge["以局部 LSE 按查询合并"]
  meta --> merge
  merge --> out["注意力结果"]
```

## 实验与评测

| 论文范围 | 作者报告 | 核验口径 |
|---|---|---|
| 表 1，RULER Top-16 | 五个检查点 1.20–1.60×；均分 74.42→75.28 | 6,500 个样本、4K–128K、TP=8、batch=1，两方均为稠密 CUDA Graph 解码；计完整生成循环，不含加载/准备/序列化。三模型涨、两模型降，64K 五模型分数均低于 FlashMoBA。 |
| 表 3–4，受控设备计时 | Top-32 完整注意力设备路径 2.16–2.56×；Top-64 路由 + CSC 6.99–11.25× | 只在对应的捕获张量和消融协议下成立，不能套作整模型加速。 |
| 表 2，Qwen3-4B | Top-16/32/64 分别 0.996×、1.225×、1.602× | 单次 100 步、同优化执行后端、适配的反向；不是公开默认前向 API 直接支持训练。 |

### 方法对比

FlashMoBA 用固定 Top-K 和按 Q 范围分配；同后端对照显示 Top-16 的主要加速来自执行改造，不是阈值单独带来的。高预算才更明显地受益于避免维护固定候选集。[FlashAttention](paper-2205-14135-flashattention.md) 提供分块在线 softmax 的对照，不等同于选择稀疏块。

## 结论

收益来自稀疏选择与执行协同，不能用一个加速倍数替代软硬件条件和质量边界。

- 校准并报告实际保留的查询–块对数量及每行分布。
- 先在同一后端对照 Top-K 和阈值，再分离路由、预填充、解码和整个请求。
- 保留长上下文分段分数，重点检查平均值可能掩盖的 64K 退化。
- 对部署重新测量并发、显存和尾延迟；无 SM90 时，不能套用论文主路径加速比。

## 工程实践

在受支持环境构建后，先跑 `examples/selector_attention.py --seq-len 512 --alpha 0.9 --check` 对照独立 FP32 参考，再用本地工作负载检查预算和质量。默认动态 block128 仅适用 SM90、BF16、head dim 128、因果与推理环境；不兼容时显式报错，非自动降级。紧凑 CSC 有主机同步，整条默认前向不是 CUDA Graph 安全路径。仓库的 Block-8 与固定 Top-K 另有接口和约束。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant Ex as "examples/selector_attention.py"
  participant Pool as "flash_dynamic_mean_pool"
  participant Route as "相对阈值与 CSC/Q-CSR 构建"
  participant GPU as "moba_sm90_phase4b_csc_pipe"
  participant Merge as "moba_combine_q_csr"
  Ex->>Pool: K 与累计长度，按 128 token 池化
  Pool-->>Ex: 块均值与长度
  Ex->>Route: Q、块均值、alpha、因果及窗口
  Route-->>Ex: 选择位图压成 CSC 与反向 Q-CSR
  Ex->>GPU: 通过 SM90 wrapper 传 Q/K/V 与 CSC
  GPU-->>Merge: wrapper 传递局部输出与 LSE
  Merge-->>Ex: 按 Q 合并输出，供可选 FP32 对照
```

图据[固定版本源码](../../sources/repos/lightningmoba.md)的显式分阶段示例；组合 API 直接串起同一组步骤。本次未编译或执行 CUDA 内核。

## 局限

主数据来自 Hopper，批量/长度/实际 retention 都会改变收益。内部 GQA 检查点不公开；源码和微基准公开不等于可以完全重跑论文所有模型条件。训练 100 步的交叉熵接近不是训练到收敛的等价性；亦没有机器人闭环数据。

## 参考来源

- [arXiv v1 正文和附录](../../sources/papers/lightningmoba-arxiv-2611-26268.md)
- [官方 BSD-3-Clause 源码与入口](../../sources/repos/lightningmoba.md)

## 关联页面

- [模型架构纵深 Stage 5](../../roadmap/depth-model-architecture.md)：硬件适配及代价口径。
- [推理与服务](../methods/ai-model-serving-inference.md)：把内核收益与线上指标分开。
- [模型压缩](../methods/ai-model-compression.md)：路由稀疏和权重量化是不同层面的优化。

## 推荐继续阅读

先读论文 §3 与附录 E 看懂元数据和执行，再对照表 1、4、5 与源码示例测量范围。
