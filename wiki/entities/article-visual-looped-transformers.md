---
type: entity
tags: [blog, transformer, llm, recurrent-depth, kv-cache, inference, architecture]
status: complete
updated: 2026-12-23
project_id: visual-guide-looped-transformers
project: https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-looped-transformers
related:
  - ../concepts/general-looped-models.md
  - ../concepts/transformer.md
  - ../methods/ai-model-serving-inference.md
  - ../methods/ai-model-compression.md
  - ./inkling-2-mini.md
  - ./paper-attention-residuals.md
  - ./raschka-december-2026-llm-roundup.md
  - ./article-visual-multimodal-generation.md
  - ../../roadmap/depth-model-architecture.md
sources:
  - ../../sources/blogs/visual_looped_transformers_2026-12-22.md
  - ../../sources/blogs/thinkingmachines-inkling-2-mini-20261120.md
  - ../../sources/models/inkling-2-mini-model-card.md
  - ../../sources/sites/zai-glm-5-4-loop-transformer.md
original:
  - ../../sources/blogs/visual_looped_transformers_2026-12-22.md
summary: "Maarten Grootendorst 的循环 Transformer 图解长文：以 Inkling 2 Mini 与 GLM-5.4 为双主案例，拆解 Prelude/Core/Coda 结构、潜推理与知识分离、稳定门控、KV 缓存复用及两种训练路径，并附一手论文核验边界。"
---

# A Visual Guide to Looped Transformers

## 一句话定义

这篇图解综述以 **Inkling 2 Mini** 与 **GLM-5.4** 为主案例，拆解**循环 Transformer（Looped Transformer）**如何通过重复执行共享中间层栈，在不增加静态参数显存的情况下扩展模型有效深度与潜空间计算，并对比跨循环稳定、KV 缓存压缩与训练路线。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| LLM | Large Language Model | 大语言模型；本文讨论的对象范畴 |
| CoT | Chain-of-Thought | 通过生成更多显式推理 token 扩展计算 |
| VRAM | Video Random Access Memory | GPU 显存；循环主要缓解静态权重占用而非原始算力 |
| FLOPs | Floating-Point Operations | 浮点运算量；循环 $R$ 遍核心层仍需约 $R$ 倍该层算力 |
| MoE | Mixture of Experts | 稀疏专家层；图解用独立门控解释跨轮专家选择的变化 |
| AttnRes | Attention Residuals | 沿深度轴用 softmax 加权聚合前层/块输出，替代等权残差相加 |
| MLA | Multi-head Latent Attention | GLM-5.4 用于压缩全局 KV 缓存的注意力结构 |
| DSA | DeepSeek Sparse Attention | GLM-5.4 结合稀疏索引复用以减少第二轮重索引开销 |
| KV | Key–Value | 自注意力推理阶段缓存的历史键值张量 |
| DEQ | Deep Equilibrium Model | 以隐藏状态收敛到固定点解释迭代层更新的框架 |
| MoR | Mixture-of-Recursions | 按 token 动态路由不同递归深度并仅按需缓存 KV 的方法 |
| ACT | Adaptive Computation Time | 允许简单 token 提前退出循环的自适应计算机制 |

## 为什么重要

传统大模型缩放主要靠两条轴：增加静态参数（堆叠更多独立解码器层）或增加外显推理长度（写更长的 CoT）。**循环 Transformer** 打开了第三条工程轴——**深度权重共享**：

- **显存受限场景更有弹性**：当部署瓶颈在静态权重显存时，循环同一组 Core 层可以在不增加磁盘/显存参数的前提下获得更多层前向应用。
- **区分「知识容量」与「知识操控」**：多循环几次不增加记忆事实的参数容量，但能反复精炼隐藏状态与下一 token 分布，适合需要多步组合推理而非纯记忆召回的任务。
- **暴露出真实系统瓶颈**：循环不是免费午餐——激活发散、MoE 路由坍缩以及长上下文（如 1M token）下的多轮 KV 缓存膨胀，才是把论文思路落成可用模型的关键工程问题。

## 流程总览

下图概括文章讲解的循环 Transformer 数据流。跨轮状态的传递方式依模型而定，早退只适用于支持自适应深度的架构。

```mermaid
flowchart TB
  In["输入 token 嵌入"] --> Pre["Prelude：前置非循环层（执行 1 次）"]
  Pre --> Core["Core：执行一轮共享权重核心层"]
  Core --> Gate{"达到轮数上限或满足早退条件？"}
  Gate -->|"否：传递本轮状态或块消息"| Stab["跨轮更新：锚定或门控混合"]
  Pre -. "仅用于注入 Prelude 的方案" .-> Stab
  Stab -->|"供下一轮使用"| Core
  Gate -->|"是"| Coda["Coda：末尾非循环层（执行 1 次）"]
  Coda --> Out["下一 token 预测"]
  Core <-->|"按策略读写"| KV["KV 缓存：混合注意力 / 全局共享加滑窗 / 按需 / 仅末轮"]
```

## 核心原理

### 1. 标准 vs 循环 Transformer 与资源权衡

| 维度 | 标准 Decoder-only Transformer | 循环 Transformer（Prelude + Core × $R$ + Coda） |
| --- | --- | --- |
| 权重组织 | 每层独立权重，依次执行一次 | 外层 Prelude/Coda 各执行一次；中间 Core 共享权重执行 $R$ 次 |
| 循环轴（对照 RNN） | 无循环 | 并行处理 token，沿**解码器深度**纵向循环（RNN 沿**时间**横向循环） |
| 静态参数显存（VRAM） | 随层数线性增长 | 显著节省（只存一套 Core 权重） |
| 原始计算量（FLOPs） | 单遍层数 | Core 部分乘以 $R$（不省计算量） |
| 文章概括的适用边界 | 固定 FLOPs 下通常拥有更多独立参数而占优 | 固定 VRAM 受限时通过多次复用已存权重获益 |

> **核验说明**：Thinking Machines Lab 在未剪枝训练实验中报告，非循环基线的实际训练算力少 7.5%；按该基线的缩放曲线外推，匹配循环版的验证损失需要超过循环版 1.5 倍的训练算力。Ekbote 等在 `arXiv:2610.40325v1` 的稠密模型消融中区分了两种预算：固定参数量时整栈循环通常更强，固定训练 FLOPs 时中段循环回报更高。比较结果时需同时说明架构、预算与指标。

### 2. 三种推理缩放路径

| 路径 | 扩展什么 | 序列长度变化 | 核心直觉 |
| --- | --- | --- | --- |
| Chain-of-Thought（CoT） | 显式生成的推理 token 数 | 变长 | 把思考步骤写进输出文本 |
| 潜空间推理（如 Coconut） | 连续隐状态回送作为下一步输入 | 变长（潜思考步） | 用连续向量代替离散词嵌入 |
| Looped Transformer | 单 token 内 Core 层的循环次数 $R$ | **固定** | 在同一位置内多次精炼隐状态与概率分布 |

文章还指出：循环架构支持 **token 级自适应早退**（如 ACT、Ouro、Mixture-of-Recursions），让 “the” / “this” 等低难度 token 提前退出，把额外循环预算留给更难的位置。但需注意，已发布的固定三遍 Inkling 2 Mini **并不**具备动态早退开关（可变循环仅见于其配套研究模型）。

### 3. 跨循环稳定机制（避免激活冲击）

朴素重复执行层栈容易造成激活爆炸与隐藏状态分布漂移。文章对比三种稳定方案：

| 方案 | 代表 | 机制要点 |
| --- | --- | --- |
| Prelude 锚定（Anchoring） | Geiping et al. (2025) | 每轮循环重新注入 Prelude 输出，约束隐藏状态不漂移 |
| Block AttnRes + 低秩门控 | [Inkling 2 Mini](./inkling-2-mini.md) | 将层分组为块，每轮从 Prelude 输出重启；上一轮保存的块输出 $m$ 横向传入当前循环各解码器，文章描述在 $Q$ / $K$ / $V$ / MoE 四路各用独立 rank-64 门控按 $(1-f)x + gm$ 混合，训练初 $f,g$ 置 0（门控闭合）逐步开启；独立 MoE 门控有助于跨轮激活不同专家 |
| Per-Token Update Gates | GLM-5.4 | 不重启 Prelude，由小型逐 token 门控动态控制每轮对隐藏状态的更新幅度；步长趋近零时近似收敛（文章类比 DEQ 固定点直觉） |

### 4. 四类 KV 缓存控制策略

长上下文（如 1M token）下每轮独立存储全局 KV 会成倍增大内存占用，文章对比四条工程路线：

| 模型 / 方法 | Core 规模与循环次数 | KV 缓存策略 |
| --- | --- | --- |
| Inkling 2 Mini | 12 层 × 3（有效 48 层 / 静态 24 层） | 混合注意力：每轮 2 层全局 + 10 层 1,024-token 局部滑窗（5:1），降低每轮 KV 开销 |
| GLM-5.4 | 28 层 × 2（有效 106 层 / 静态 78 层） | MLA + DSA；Loop 2 复用 Loop 1 压缩全局 KV 与 DSA 索引，仅额外写入 Loop 2 局部滑窗 KV |
| Mixture-of-Recursions（MoR） | 轻量路由器动态分配深度 | 逐轮缓存仅保存当轮被选中的 token；论文另评估了后续轮复用首轮全量 KV 的变体 |
| Dory1.0-4B（`arXiv:2611.03998`） | 4B nGPT，弹性深度（1/2/4 轮） | 当前轮查询读取历史 token 的末轮 KV；新 token 的 KV 逐轮覆盖，使注意力 KV 缓存保持单轮的大小 |

### 5. 两种训练路线

- **从零预训练 + 剪枝蒸馏（Inkling 2 Mini）**：零初始化 rank-64 门控并从头预训练，midtraining 将每层专家从 384 剪枝至 128，再以约 1T token 蒸馏修复，随后进行 SFT 与 RL。
- **基于成熟基座续训引入循环（GLM-5.4）**：直接从已训练的 78 层 GLM-5 检查点出发，只循环中间 28 层续训，将有效深度提升至 106 层，复用预训练阶段已获取的参数知识。

## 工程实践

阅读或评估新的循环 Transformer 模型时，可按文章框架与一手核验清单逐项拆解：

1. **先画层分工**：静态层数多少？Prelude / Core / Coda 各几层？循环次数是固定还是推理期可变？
2. **核查稳定设计**：是否每轮重注入 Prelude？是否带零初始化门控、AttnRes 或逐 token 更新门控？若是 MoE，是否防止跨轮路由重复选同一批专家？
3. **核算 KV 缓存上限**：按实际目标上下文长度（如 32K/256K/1M）分别计算全局层与局部滑窗层的 KV 字节数，确认是每轮独立缓存、共享首轮全局 KV 还是只留末轮。
4. **分开测算收益与延迟**：分别对比参数容量任务（事实回忆）与多步推理任务（代码/规划），并在目标硬件实测单遍与多遍的解码延迟（不要把省 VRAM 误读为省 FLOPs）。
5. **交叉回查一手源**：将图解教程中的简化表述与官方 `config.json`、原论文摘要及模型卡逐项对照。

## 局限与风险

- **综述非实验论文**：本文为 Maarten Grootendorst 的教学型图解文章，无新增统一基准实验，也不含机器人动作输出或真机闭环证据。
- **局部表述与一手源的口径差异**（本次核验发现）：
  - **外层是否循环**：文章在 “Keeping those outer layers unlooped tends to result in a better balance between speed and performance” 后引用 `arXiv:2610.40325`，但该论文摘要实际指出：**固定参数预算**下循环全栈通常质量最强，**固定训练 FLOPs** 下循环中间块回报更高。
  - **固定 FLOPs 结论**：文章概括固定 FLOPs 下常规模型通常更好，而 Thinking Machines Lab 官方 scaling ladder 在未剪枝 MoE 变体上报告循环版反而更省训练计算；该权衡高度依赖架构与预算设置。
  - **细节来源区分**：Inkling 2 Mini 的 24 层结构、滑窗大小与层比例可查官方 HF `config.json` 的 `text_config`；Core 范围、固定三轮和 rank-64 可查其中的 `loop_config`。官方技术博客确认跨轮消息门控及初始关闭。显式公式 `(1 - f)x + gm`、Q/K/V/MoE 四路独立门控以及 Inkling 2 Small 约 600B 参数量在此按图解作者的描述引用。
  - **GLM-5.4 发布范围**：以 [智谱官方博客归档](../../sources/sites/zai-glm-5-4-loop-transformer.md) 所列地址为准。该发布页列出 Chat、Coding Plan 与 ZCode 入口，权重列为计划发布，未提供对应模型实现。逐 token 门控调节的是每轮更新幅度，发布页把按难度动态分配轮数列为后续研究。
- **版权限制**：文章为公开免费阅读但带 `©` 版权标识，未声明开放许可，本页不搬运原图与原文段落。

## 源码运行时序图

不适用：本文是面向多篇工作与两个模型的图解技术综述，文章本身未提供统一的可运行循环 Transformer 实现代码（文末 GitHub 链接属于作者 AI Agents 书籍仓库）。具体推理接口与调用顺序请见 [Inkling 2 Mini](./inkling-2-mini.md) 的源码运行时序图或各原论文仓库。

## 关联页面

- [通用循环模型：循环深度与一手证据](../concepts/general-looped-models.md) — 纵览时间/深度/生成/潜状态四轴循环与 LoopWM、GLM-5.4 证据边界。
- [Inkling 2 Mini](./inkling-2-mini.md) — 本文第一主案例的完整模型卡、实验口径与官方推理调用链。
- [Attention Residuals：让残差沿网络深度选择信息](./paper-attention-residuals.md) — `arXiv:2603.15031` 一手论文实体页。
- [12 月 LLM 研究月报（Raschka）](./raschka-december-2026-llm-roundup.md) — DGX Spark 上可变循环检查点的逐遍延迟实测对照。
- [Transformer](../concepts/transformer.md) — 标准解码器架构与自注意力底座。
- [AI 模型服务与推理](../methods/ai-model-serving-inference.md) — KV 缓存、显存带宽与推理延迟优化视角。
- [AI 模型压缩与推理优化](../methods/ai-model-compression.md) — 对照量化、剪枝蒸馏与权重共享各自节省的显存与算力。
- [A Visual Guide to Multimodal Generation](./article-visual-multimodal-generation.md) — 同作者的另一篇图解综述。
- [模型架构纵深路线（Stage 1）](../../roadmap/depth-model-architecture.md) — 在骨干族谱阶段对照标准与循环深度架构。

## 参考来源

- [原文归档与 14 条脚注核验备注](../../sources/blogs/visual_looped_transformers_2026-12-22.md)
- [Inkling 2 Mini 官方技术博客归档](../../sources/blogs/thinkingmachines-inkling-2-mini-20261120.md)
- [Inkling 2 Mini 官方模型卡及配置归档](../../sources/models/inkling-2-mini-model-card.md)
- [GLM-5.4 官方研究博客归档](../../sources/sites/zai-glm-5-4-loop-transformer.md)

## 推荐继续阅读

- [原文：A Visual Guide to Looped Transformers](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-looped-transformers)（含全部 33 张原创图解）
- [How to Loop Your Transformer（arXiv:2610.40325）](https://arxiv.org/abs/2610.40325)
- [Dory1.0-4B: A Looped Normalized-GPT（arXiv:2611.03998）](https://arxiv.org/abs/2611.03998)
- [Mixture-of-Recursions（arXiv:2507.10524）](https://arxiv.org/abs/2507.10524)
