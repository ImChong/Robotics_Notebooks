---
type: entity
project_id: ponderlm-2
arxiv: "2509.23184"
code: https://github.com/LUMIA-Group/PonderLM-2
tags: [paper, llm, transformer, latent-reasoning, inference, kv-cache, sjtu, shanghai-ai-lab, shanghai-innovation-institute, sysu]
status: complete
updated: 2026-11-29
related:
  - ../concepts/general-looped-models.md
  - ./paper-loop-behind.md
  - ./paper-inner-thinking-transformer.md
  - ../concepts/llm-inference-vram-estimation.md
  - ../../roadmap/depth-model-architecture.md
sources:
  - ../../sources/papers/ponderlm-2.md
  - ../../sources/repos/lumia-ponderlm-2.md
original:
  - ../../sources/papers/ponderlm-2.md
summary: "PonderLM-2 在下一真实 token 前将末层隐藏向量回灌为连续输入，训练用 Jacobi 近似并行；以额外训练 FLOPs 和推理 KV 缓存换取同推理 FLOPs 下更小的骨干。"
---

# PonderLM-2: Pretraining LLM with Latent Thoughts in Continuous Space｜用连续潜思考预训练语言模型

## 一句话定义

**PonderLM-2 在输出下一真实 token 之前，把末层隐藏向量当作额外输入送回同一 Transformer；训练时用 Jacobi 迭代并行估计各 token 的潜输入。** 潜步骤不会成为用户可见文本。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| LLM | Large Language Model | 自回归语言模型 |
| CoT | Chain of Thought | 可见的逐步思维链；和连续槽位是两种额外计算分配 |
| CPT | Continual Pretraining | 从现有权重继续预训练 |
| PPL | Perplexity | 词元预测困惑度，越低越好 |
| KV | Key-Value Cache | 注意力缓存；潜槽会额外占位 |
| FLOPs | Floating-Point Operations | 计算量，不等同于端到端延迟 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 作者 | Boyi Zeng、He Li、Shixiang Song、Yixuan Wang、Zitong Wang、Ziwei He、Xinbing Wang、Zhouhan Lin |
| 机构 | 上海交通大学、上海创智学院、上海人工智能实验室、中山大学 |
| 版本 | 2025-09-27 首发；[arXiv v4](https://arxiv.org/abs/2509.23184v4) 于 2026-03-08 修订；[ICML 2026](https://icml.cc/virtual/2026/poster/60609) |
| 开放资源 | [官方训练与推理源码](https://github.com/LUMIA-Group/PonderLM-2)；[Pythia-1.4B](https://huggingface.co/zeng123/PonderLM-2-Pythia-1.4b) 与 [Pythia-410M](https://huggingface.co/zeng123/PonderLM-2-Pythia-410m) checkpoint |

## 为什么重要

它把语言模型的参数容量和生成每个 token 所用的计算拆开：可以少存权重、让同一骨干多前向一次。但部署瓶颈可能转到更长的前缀预填充和 KV 缓存，不能用参数量替代时延或显存预算。

## 核心原理与方法

1. **按 token 水平增加计算**：真实 token 的输入 embedding 经因果 Transformer 得到末层状态；下一个槽直接接收这个向量，再计算最终 logits 来预测下一真实 token。潜步不需要先做词表采样，也不局限于词表 embedding 的加权和。
2. **训练避免逐 token 串行**：先用普通输入产生初值；每轮把真实 token embedding 与上一轮的潜向量交错，对整段并行前向，从真实槽等对应位置读出更新的潜状态；最后对潜步骤之后的下一真实 token 做交叉熵监督。每一轮可并行，轮与轮有依赖。
3. **分开数两种迭代**：潜思考数决定每个真实 token 有几个连续槽；Jacobi 轮数决定一次整段状态估计更新几次。论文单潜步的因果更新推导给出至多序列长度次的最坏情况稳定界；几轮内接近数值精度是特定实验观察，不是一律 2–3 轮精确。
4. **位置容量与缓存容量不同**：连续槽沿用对应真实 token 的位置 ID，保留原 token 的位置跨度；它们仍参加注意力并占用缓存，单潜步大致加倍同骨干的 KV 槽。

## 流程总览

```mermaid
flowchart TD
    Corpus["通用预训练文本与真实 token"] --> Init["真实 token 前向，估计潜向量初值"]
    Init --> Interleave["交错真实 embedding 与上一轮潜状态"]
    Interleave --> Jacobi["因果掩码下整段并行前向"]
    Jacobi --> Stop{"达到训练迭代预算"}
    Stop -->|否| Interleave
    Stop -->|是| Loss["最后潜槽读出，监督下一真实 token"]
    Loss --> Model["学习共享的 Transformer 权重"]
    Model --> Decode["推理时先处理真实 token，再回灌潜向量"]
    Decode --> Output["输出头读出下一个真实 token"]
```

## 源码运行时序图

按[公开 Pythia-1.4B checkpoint 的 GPT-NeoX 实现](../../sources/repos/lumia-ponderlm-2.md)绘制缓存分支；这是源码检查，未运行权重。

```mermaid
sequenceDiagram
    autonumber
    participant Client as Transformers generate
    participant Wrapper as GPTNeoXForCausalLM forward
    participant Core as GPTNeoXModel
    participant Cache as KV cache
    participant Head as embed_out
    Client->>Wrapper: 提示 token，启用缓存
    Wrapper->>Core: 生成初值并 Jacobi 更新交错潜槽
    Wrapper->>Core: 最终交错前向，构建前缀缓存
    Core->>Cache: 写入真实槽与潜槽的 K/V
    Wrapper->>Head: 从前缀末槽取得首个预测 logits
    Head-->>Client: 返回 logits，生成器选真实 token
    loop 后续真实 token
        Client->>Wrapper: token 和非空缓存
        Wrapper->>Core: 前向真实 token
        Core->>Cache: 更新缓存
        Core-->>Wrapper: 末层隐藏向量
        Wrapper->>Core: 回灌隐藏向量，再前向一次
        Core->>Cache: 更新潜槽缓存
        Wrapper->>Head: 从第二次前向读出 logits
        Head-->>Client: 生成器按 logits 选择下一 token
    end
```

## 实验与评测

| 设定 | 作者报告结果 | 比较边界 |
|---|---|---|
| Pythia 300B Pile，表 2 | PonderLM-2 1.4B：九项均值 0-shot 58.5%、5-shot 59.5%；原版 Pythia-2.8B：57.3%、57.6% | 同语料量，非同训练 FLOPs；并非每项都提升 |
| LLaMA 26B token，表 3 | 1.4B 变体 vs 2.8B vanilla：0-shot 52.3% vs 49.8%，5-shot 51.9% vs 50.6%，吞吐 111.55 vs 110.50 token/s | 两者都约为原版 1.4B 的 2× 推理 FLOPs；原版 1.4B 在该设置为 221.19 token/s |
| LLaMA-3-3B 持续预训练，表 4 | 同一 5B SlimPajama 配置下，PonderLM-2 CPT vs 标准 CPT 的 5-shot 均值为 67.7% vs 66.2% | 需要训练，不是对现成权重免费插步 |
| LLaMA-410M 多潜步，附录 G | 6B token 下，0/1/3/5 潜步的九项均值为 39.7%/42.3%/44.4%/44.9% | 对应各自训练配置，潜步越多不保证每项都提升 |

附录 H 的同设置消融中，完整方法 Pile PPL 11.197，改用词嵌入加权为 11.419，去 Jacobi 为 11.622，改残差而不交错为 11.748。附录 J 用语言头读潜向量只是分析探针；置信度变化不能证明潜向量包含可审计的推理步骤。

## 结论

论文支持用更小的参数体积与额外的预训练/潜槽计算，改善特定语言基准的同推理预算表现。

- 比较时同时固定数据量、训练计算和推理口径；1.4B/2.8B 的等推理预算不代表等训练成本。
- 分开实测长提示预填充、单 token 解码、峰值显存和给定并发的吞吐，避免用一次吞吐替代所有部署指标。
- 使用发布权重时按实际配置检查潜步和缓存，模型大小不等于可服务上下文或并发上限。
- 先把它当语言骨干设计参考，机器人任务还需单独验证语义成功率与闭环延迟。

## 与其他工作对比

| 工作 | 额外计算放在哪里 | 差异 |
|---|---|---|
| PonderLM | 词表概率加权得到的 embedding 回输 | PonderLM-2 直接回灌连续顶层状态，且按位置交错 |
| [Loop Behind](./paper-loop-behind.md) | 对已读出的历史 token 补共享层循环，使深层 KV 服务未来 token | PonderLM-2 将潜槽放在当前读出之前，不把额外计算延后 |
| [Inner Thinking Transformer](./paper-inner-thinking-transformer.md) | 为 token 分配自适应的内部思考深度 | 此处主要比较固定潜步的训练与解码，不等于自适应停机 |
| 文本 CoT | 在回答前产生额外可见文本 | 连续槽是逐 token 的内部向量；论文中两者也可叠加 |

## 工程实践

- 代码为 Apache-2.0；用仓库 70M quickstart 检查训练栈，或从作者发布的 410M / 1.4B 权重起步。权重自带 Python 模型类，部署前固定修订、审阅和隔离，不盲开远程代码执行。
- 复现实验应记录两个不同参数：`num_latent_thoughts` 和 `num_jacobi_iterations`。论文的 2/3 轮、仓库 GPT-NeoX 训练随机采样的 2/3/4、以及 1.4B checkpoint 预填充配置的 4，并非同一设置。
- 发布 checkpoint 配置默认 `use_cache: false`，模型卡推理示例显式开启它。实际缓存解码分支针对单潜步；不要只修改配置就认定多潜步缓存路径被正确启用。

## 局限与风险

训练成本、参数内存、缓存内存分别计账。论文估算单潜步方案在 2 或 3 轮 Jacobi 下平均训练 FLOPs 约为同尺寸普通模型的 8×，且单潜步约加倍其 KV 缓存。结果来自语言评测，本次未重训或执行权重推理，也无机器人或低层控制闭环证据。

## 关联页面

- [通用循环模型](../concepts/general-looped-models.md) — 按时间、深度或潜槽区分循环轴。
- [Loop Behind](./paper-loop-behind.md) — 对照读出之前和之后的解码计算。
- [LLM 推理显存估算](../concepts/llm-inference-vram-estimation.md) — 分开计算权重和 KV。
- [AI 模型推理服务](../methods/ai-model-serving-inference.md) — 在目标运行时单测前缀处理、解码和峰值显存。
- [集体推理时扩展](../methods/rlcr-collective-inference-time-scaling.md) — 多候选聚合与单序列内部潜槽是两类计算分配。
- [模型架构纵深 Stage 5](../../roadmap/depth-model-architecture.md) — 规模、时延与部署。

## 参考来源

- [PonderLM-2 v4 全文归档](../../sources/papers/ponderlm-2.md)
- [发布代码、权重配置与运行路径](../../sources/repos/lumia-ponderlm-2.md)

## 推荐继续阅读

- [arXiv v4 HTML](https://arxiv.org/html/2509.23184v4) · [PDF](https://arxiv.org/pdf/2509.23184v4)
- [作者官方实现与复现脚本](https://github.com/LUMIA-Group/PonderLM-2)
