# A Visual Guide to Looped Transformers

- **类型：** 技术综述 / 图解教程
- **作者：** Maarten Grootendorst
- **所属专栏：** Exploring Language Models（Substack）
- **副标题：** Exploring Large Language Models that loop!
- **发布日期：** 2026-12-22（JSON-LD `datePublished`: `2026-12-22T15:42:55+00:00`；页面 `article:modified_time`: `2026-12-22T15:44:24.053Z`）
- **原文：** <https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-looped-transformers>
- **访问与许可：** 网页公开免费阅读（`isAccessibleForFree: true`），页面含 `©` 版权标识，未声明 Creative Commons 等开放许可；本文仅提炼结构与观点，不复制全文或原图。
- **核对范围：** 2026-12-23 通读文章正文全部章节（What Is a Looped Transformer? / Latent Reasoning / The Loop / KV Cache / Training / Conclusion）、全部 14 条脚注及文中关键外链；交叉核对 Inkling 2 Mini 官方博客与 Hugging Face `config.json`、GLM-5.4 官方博客、arXiv:2610.40325v1 的预算对照、arXiv:2611.03998v1 §6.1 与 arXiv:2507.10524v1 §2.2.2 的缓存策略。网页未标明版本号。
- **通读：** 已完成
- **代码范围：** 文末推广作者书籍 *An Illustrated Guide to AI Agents* 及其 GitHub 仓库（`HandsOnLLM/An-Illustrated-Guide-To-AI-Agents`）；本文本身是图解综述，未提供对应的统一可运行循环 Transformer 实现代码。

## 内容摘要

文章以 **33 张配图**（作者自述 “over 30 custom visuals”）梳理大语言模型中兴起的第三条缩放思路——**循环 Transformer（Looped Transformers）**，并以 **Inkling 2 Mini**（Thinking Machines Lab，开放权重）与 **GLM-5.4**（Z.ai，发文时未开放权重）为双主案例逐层拆解：

1. **基本结构（Prelude / Core / Coda）**：将解码器层栈分为只执行一次的前置编码层（Prelude）、共享权重循环 $R$ 次的中间核心层（Core）与只执行一次的末尾预测层（Coda）。类比 RNN 沿序列时间横向循环，循环 Transformer 在并行自注意力之上沿解码器深度纵向循环。
2. **显存与算力的权衡**：循环节省参数显存（VRAM），但不减少原始前向计算量（FLOPs）。文章概括：固定 VRAM 时循环模型可复用已存解码器获得更高性能；固定 FLOPs 时常规模型因拥有更多独立参数而通常占优。
3. **潜空间推理与早退**：对比三种推理缩放方式——CoT（增加输出 token 数）、潜空间推理（如 Coconut 将连续隐状态回送为下一步输入）与循环 Transformer（保持序列长度不变，在单步内迭代精炼下一 token 分布）。文章强调「知识容量（knowledge capacity）」与「知识操控（knowledge manipulation）」的分离：循环不增加静态记忆事实（如 SimpleQA 不受益），主要帮助需要多步操控知识的任务，也可配合早退（ACT、Ouro、Mixture-of-Recursions）让简单 token 提前退出。
4. **跨循环稳定机制（The Loop）**：朴素重复执行会导致激活爆炸与分布漂移。文章对比三条路线：
   - **Prelude 锚定（Geiping et al., 2025）**：每轮循环重新注入 Prelude 输出以稳住隐状态。
   - **Inkling 2 Mini（Block AttnRes + 低秩门控）**：循环中间 12 层（Core）3 次；每轮从 Prelude 输出重新开始，通过 Block Attention Residuals 将上一轮各块输出 $m$ 横向传给当前循环，并在 $Q$、$K$、$V$ 与 MoE 四个路径上分别使用独立的 rank-64 低秩门控按 $(1 - f)x + gm$ 混合（训练初期 $f, g$ 初始化为 0 以闭合门控，防止激活冲击；独立 MoE 门控避免路由在各轮重复激活相同专家）。
   - **GLM-5.4（Per-Token Update Gates）**：不使用 Prelude 重启，而是在每轮使用逐 token 更新门控调节隐藏状态更新幅度；文章联系 Deep Equilibrium Models（DEQ）解释步长收敛直觉。
5. **KV 缓存优化（KV Cache）**：在 1M 上下文窗口下，每轮独立存全局 KV 会成倍膨胀显存。文章对比四类做法：
   - **Inkling 2 Mini**：循环内采用混合注意力（2 层全局 + 10 层 1,024-token 局部滑窗，5:1 比例）。
   - **GLM-5.4**：在 28 层 Core 上结合 MLA 与 DeepSeek Sparse Attention（DSA）；Loop 2 直接复用 Loop 1 的压缩全局 KV 与 DSA 索引，仅新增自身局部滑窗 KV。
   - **Mixture-of-Recursions（MoR）**：仅对被路由到更深循环的 token 缓存 KV。
   - **NVIDIA Dory1.0-4B**：仅保留最后一轮循环的 KV 缓存，使 KV 显存随 1/2/4 轮保持平坦。
6. **训练路线（Training）**：
   - **Inkling 2 Mini**：从零预训练（零初始化 rank-64 门控逐步开启），midtraining 将每层专家从 384 剪枝至 128，再以约 1T 蒸馏 token 恢复，最后做 SFT 与 RL。
   - **GLM-5.4**：跳过从零预训练，直接从已训练的 78 层 GLM-5 检查点继续训练并循环中间 28 层，使有效深度从 78 层增至 106 层（静态层数仍为 78）。
7. **总结对照**：Inkling 2 Mini 实际 24 层、有效 48 层（文章称与非循环兄弟模型 Inkling 2 Small 约 600B 参数、48 层同深）；GLM-5.4 实际 78 层、有效 106 层。

## 14 条脚注与一手核验备注

| # | 原文引用 | 本库已有归档 / 核验状态 |
| --- | --- | --- |
| 1 | Thinking Machines Lab, *Inkling 2 Mini* (2026) | 已归档：[博客](../blogs/thinkingmachines-inkling-2-mini-20261120.md)、[模型卡](../models/inkling-2-mini-model-card.md)；`config.json` 已核实 24 层、`core_start=6`、`core_end=18`、`num_passes=3`、`gate_rank=64`、`sliding_window_size=1024`、`model_max_length=1048576`、128 专家/选 8、20 局部 + 4 全局（Core 内 10 局部 + 2 全局）。**注意**：`(1 - f)x + gm` 显式公式、Q/K/V/MoE 四路独立门控及 Inkling 2 Small “almost 600B” 参数量见于本文，未在所抓官方博客摘要段落中直接出现。 |
| 2 | Z.ai, *GLM-5.4: Toward Generalized Coding with Our First Loop Transformer* (2026) | 在浏览器复核了[官方博客归档](../sites/zai-glm-5-4-loop-transformer.md)所列的 `https://z.ai/blog/glm-5.4`；图解原文脚注指向 `https://www.z.ai/blog/glm-5-4`。官方说明确认中间 28 层执行两轮、逐 token 更新门控、稀疏 KV 和索引复用、独立局部滑窗；发布页提供服务入口，权重列为计划发布。 |
| 3 | Ekbote et al., *How to Loop Your Transformer* (`arXiv:2610.40325`, 2026) | 已核查摘要与 HTML v1（HTTP 200）。**口径差异**：本文在 “outer layers unlooped” 后引用 `[3]`，但论文摘要明确区分——**固定参数预算**下循环整个 Transformer 通常质量最强，**固定训练 FLOPs** 下循环中间块回报更高；同时 HTML v1 证实 G-SWA 将 Loop 1 全局 KV 复用与每轮小滑窗缓存配对可逼近独立缓存质量。 |
| 4 | Hao et al., *Coconut* (`arXiv:2412.06769`, 2024) | 本库已引用（见 [general-looped-models.md](../../wiki/concepts/general-looped-models.md)） |
| 5 | Giannou et al., *Looped Transformers as Programmable Computers* (`arXiv:2301.13196`, 2023) | 未单列论文实体 |
| 6 | Yang et al., *Looped Transformers are Better at Learning Learning Algorithms* (`arXiv:2311.12424`, 2023) | 未单列论文实体 |
| 7 | Fan et al., *Looped Transformers for Length Generalization* (`arXiv:2409.15647`, 2024) | 未单列论文实体 |
| 8 | Graves, *Adaptive Computation Time for RNNs* (`arXiv:1603.08983`, 2016) | 本库已引用（见 [general-looped-models.md](../../wiki/concepts/general-looped-models.md)） |
| 9 | Zhu et al., *Ouro: Scaling Latent Reasoning via Looped Language Models* (`arXiv:2510.25741`, 2025) | 已核查摘要；本库已引用 |
| 10 | Bae et al., *Mixture-of-Recursions* (`arXiv:2507.10524`, 2025) | [HTML v1 §2.2.2](https://arxiv.org/html/2507.10524v1)：逐轮缓存只保存本轮被路由选中的 token；首轮全量 KV 缓存可供后续轮共享，这是另一种策略。 |
| 11 | Geiping et al., *Recurrent Depth Approach* (`arXiv:2502.05171`, 2025) | 已核查摘要；本库已引用 |
| 12 | Kimi Team et al., *Attention Residuals* (`arXiv:2603.15031`, 2026) | 已归档：[paper](../papers/transformer_attention_residuals_arxiv_2603_15031.md) |
| 13 | Bai, Kolter & Koltun, *Deep Equilibrium Models* (`arXiv:1909.01377`, 2019) | 本库已引用（见 [general-looped-models.md](../../wiki/concepts/general-looped-models.md)） |
| 14 | Fishman et al., *Dory1.0-4B: A Looped Normalized-GPT* (`arXiv:2611.03998`, 2026) | 摘要确认 4B 参数、nGPT 骨干、滑窗与全注意力交错、6T token（4.5T NVFP4）、256K 上下文。[HTML v1 §6.1](https://arxiv.org/html/2611.03998v1) 说明仅保存历史 token 的末轮 KV，新 token 的 KV 逐轮覆盖。表 6 在四轮设置下报告相对逐轮缓存的分差为 −2.12 至 +0.42 个百分点。 |

## 对 wiki 的映射

- [A Visual Guide to Looped Transformers](../../wiki/entities/article-visual-looped-transformers.md)
- [通用循环模型：循环深度与一手证据](../../wiki/concepts/general-looped-models.md)
- [模型架构纵深路线 Stage 1](../../roadmap/depth-model-architecture.md)
