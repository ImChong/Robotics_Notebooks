# GraphLoRA: Structure-Aware Low-Rank Adaptation for Large Language Model Recommendation（arXiv:2606.07526）

- **论文：** <https://arxiv.org/abs/2606.07526>
- **全文 PDF：** <https://arxiv.org/pdf/2606.07526v1>
- **HTML：** <https://arxiv.org/html/2606.07526v1>
- **DOI：** <https://doi.org/10.48550/arXiv.2606.07526>
- **版本与时间：** `arXiv:2606.07526v1 [cs.CL]`（交叉分类 `cs.AI`）；PDF 页眉与 arXiv 摘要页提交日期为 **2026-04-20**（`Mon, 20 Apr 2026 07:48:41 UTC`），HTML 版 `last-modified` 为 `2026-08-24`；共 **11 页**；arXiv Comments 标注 **ACL 2026 findings**
- **作者：** Lin Mu、Guoji Wang、Li Ni、Lei Sang、Zhize Wu、Peiquan Jin、Yiwen Zhang（通讯作者）
- **机构：** 安徽大学（Anhui University；Lin Mu、Guoji Wang、Li Ni、Lei Sang、Yiwen Zhang）、合肥大学（Hefei University；Zhize Wu）、中国科学技术大学（University of Science and Technology of China；Peiquan Jin）
- **代码：** <https://github.com/wgj15965/GraphLoRA>（**已开源**；核查时最新提交 `284147d`，2026-06-23；GitHub 仓库未声明许可证 `license: null`）
- **同名消歧：** 本文面向 **LLM 推荐（LLMRec）**，与跨图迁移学习同名论文 *GraphLoRA: Structure-Aware Contrastive Low-Rank Adaptation for Cross-Graph Transfer Learning*（[arXiv:2409.16670](https://arxiv.org/abs/2409.16670)，Zhe-Rui Yang et al.）以及 MoE 微调方向同名工作无关，收录时独立建页。
- **核对范围：** 通读 `arXiv:2606.07526v1` HTML 全文与 11 页 PDF（§1–9 含摘要、相关工作、背景、方法、复杂度分析、实验设置、表 1–7、图 1–4、结论、局限性、伦理声明与致谢；原文无附录）；目视核对 PDF 第 6–9 页图表（Warm/Cold 图 3 与 ML-1M 注入层扫描图 4）；另核查官方仓库 `wgj15965/GraphLoRA` 核心源码与入口。未下载 Vicuna/LLaMA 权重及数据集，未执行 GPU 训练复现。
- **通读：** 已完成

## 原文脉络与核心证据

- **问题与范式（§1–2，图 1）：** 现有 LLMRec 的协同信号对齐分两类——**输入空间对齐**（TALLRec、CoLLM、BinLLM 等，将交互历史或预训练嵌入转为文本提示或软 token）和**参数空间对齐**（CoRA，将静态预训练协同嵌入注入 LoRA 权重）。两者都将图结构视作静态外部输入，难以与 LLM 语义表征联合演进。GraphLoRA 提出**结构感知对齐**：在 LoRA 瓶颈（矩阵 `A` 与 `B` 之间）嵌入可训练的图消息传递模块（MPNN/GNN），让协同拓扑在参数空间动态传播并联合反向传播更新。
- **四阶段流程（§4，图 2）：**
  1. **协同初始化（§4.1）：** 可学习的 MF 嵌入矩阵 `E = [P; Q]`（`d_emb = 256`）同时供给输入投影与图编码器，与 LLM 联合优化。
  2. **双视图输入构造（§4.2，表 1）：** 提示模板含 `<ItemTitleList>`、`<UserID>`、`<TargetItemTitle>`、`<TargetItemID>`；投影网络 `F` 将协同嵌入映射到 `d_model`，并记录批内锚点集合 `S = {(b, t)}` 与节点映射 `π(b, t) -> n`。
  3. **图结构编码（§4.3）：** 在用户–商品二部子图上执行 `L` 层 MPNN（主实验采用 3 层 NGCF + 1-hop 邻域采样）；论文写作通过瓶颈矩阵 `W_neck ∈ R^{r×d_emb}` 压至 LoRA 秩维度 `r` 得到 `z_n`。
  4. **结构感知参数注入（§4.4）：** 仅在单一目标层 `l*`（论文报告 ML-1M 为第 31 层、Amazon-Book 为第 15 层）对协同锚点位置注入：`h_sem = A x_t`，`h_latent = λ_lora h_sem + λ_gnn z_n`（`λ_lora = 1.0, λ_gnn = 0.1`），`h = W_0 x_t + (α/r) B h_latent`；非协同 token 退化为标准 LoRA。
- **实验与数据（§5，表 2–7，图 3–4）：**
  - **数据集（表 2，沿用 CoRA 预处理）：** ML-1M（Train 33,891 / Valid 10,401 / Test 7,331；839 用户，3,256 物品）；Amazon-Book（Train 727,468 / Valid 25,747 / Test 25,747；22,967 用户，34,154 物品）。主骨干为 Vicuna-7B，LoRA `r=8` 作用在 `{q, v}`，4×RTX 3090，global batch size 8，lr `1e-4`，max seq len 1024。
  - **主对比（表 3）：** ML-1M AUC/UAUC 达 **0.7472 / 0.7102**（CoRA-MF `r=16,{q,k,v,o}` 为 0.7361 / 0.6884；CoRA-LightGCN 为 0.7128 / 0.6966）；Amazon-Book 达 **0.8205 / 0.6303**（CoRA-MF 为 0.8179 / 0.6262）。
  - **冷热启动（图 3）：** 温启动与最强基线持平或略优，冷启动优势更明显（作者解释为图邻域聚合缓解稀疏交互）。
  - **同预算公平对比与 Top-K（表 4，均为 `r=8, {q, v}`）：** ML-1M 上 CoRA-MF vs GraphLoRA 为 AUC 0.7227 vs **0.7472**、UAUC 0.6794 vs **0.7102**、NDCG@10 0.7636 vs **0.7847**；Amazon-Book 上 CoRA-MF UAUC 跌至 0.4995（作者称 "perception collapse"），GraphLoRA 为 AUC **0.8205**、UAUC **0.6303**、NDCG@10 **0.7067**。
  - **消融（表 5）：** ML-1M 上 LoRA-only(Frozen MF) 0.6981/0.6548 → Trainable MF 0.7178/0.6952 → GraphLoRA 0.7472/0.7102；GNN 变体上 NGCF（0.7472/0.7102）> GCN（0.7417/0.6934）与 LightGCN（0.7382/0.7034）。
  - **效率与注入位置（表 6，ML-1M，以 LoRA-only 为 1.000）：** GraphLoRA 可训练参数 **1.017×**（约 +1.67%）、训练时间 **1.029×**、推理时间 **1.014×**；CoRA-MF 参数 **7.635×**、训练 **1.086×**、推理 **1.009×**；Pre-A 注入（GNN 在 `A` 前）参数 **5.224×**、训练 **1.058×**、推理 **1.033×**（AUC 0.7333 / UAUC 0.6941）。
  - **注入层深度（图 4，ML-1M）：** 随层数加深总体呈上升趋势，第 0 层约 0.70，第 9 层约 0.733，第 21 层约 0.742，**第 31 层（顶层）达峰值约 0.747**。
  - **少样本与骨干鲁棒性（表 7，LLaMA-7B，Book-Crossing，TALLRec 协议）：** 16/64/256 样本下 AUC 为 **60.90 / 61.08 / 67.90**（TALLRec 为 56.36 / 60.39 / 64.38）。
- **局限与风险（§7–8）：** 验证范围仍局限于有限基准与 7B 骨干（Vicuna-7B / LLaMA-7B）；单层注入与模块变体的跨场景系统性分析留待未来；未报告更大规模工业部署吞吐与分布漂移鲁棒性；推荐系统存在放大偏见与回音室风险。

## 对 wiki 的映射

- [GraphLoRA（LLMRec）独立详情节点](../../wiki/entities/paper-graphlora-llmrec.md)
- [官方源码与运行入口核对](../repos/graphlora.md)
