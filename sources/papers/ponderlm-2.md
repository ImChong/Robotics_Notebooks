# PonderLM-2: Pretraining LLM with Latent Thoughts in Continuous Space

- **类型：** paper
- **原文：** [arXiv:2509.23184v4](https://arxiv.org/abs/2509.23184v4) · [HTML](https://arxiv.org/html/2509.23184v4) · [PDF](https://arxiv.org/pdf/2509.23184v4) · [ICML 2026 会议条目](https://icml.cc/virtual/2026/poster/60609)
- **版本：** v1 2025-09-27；本页依据 v4（2026-03-08）。
- **作者：** Boyi Zeng、He Li、Shixiang Song、Yixuan Wang、Zitong Wang、Ziwei He、Xinbing Wang、Zhouhan Lin
- **机构：** 上海交通大学（含 LUMIA Lab）、上海创智学院、上海人工智能实验室、中山大学
- **代码：** https://github.com/LUMIA-Group/PonderLM-2；见[源码与权重归档](../repos/lumia-ponderlm-2.md)
- **核对范围：** v4 正文 §1–6，图 1–9、表 1–5，附录 A–J（逐任务与跨骨干结果、测试时扩展、Jacobi 推导与数值诊断、训练成本、多潜步/消融、缓存、探针解码）。
- **通读：** 已完成

## 原文要点

- **方法（§3）**：预训练时学习在普通 token 后插入最后一层的连续隐藏状态作为下一输入，不对其采样离散词。训练先估计隐藏状态，交错真实 token 和上轮隐藏状态，做少量位置并行的 Jacobi 更新，最终在最后潜状态槽监督下一真实 token。真实与潜槽共用对应位置编码；这不等于共用同一个缓存槽。
- **主要结果（表 2、表 3）**：300B Pile token 下，Pythia-1.4B 变体的九项平均 0/5-shot 分别为 58.5%/59.5%，原版 Pythia-2.8B 为 57.3%/57.6%。26B-token LLaMA 对照下，1.4B 变体和 2.8B vanilla 分别为 52.3%/51.9% 与 49.8%/50.6%；作者报告两者都约为 vanilla 1.4B 的 2×推理 FLOPs，吞吐分别为 111.55 与 110.50 token/s。
- **成本与外推（§4.3、附录 F/I）**：论文估算单潜步、2 或 3 轮 Jacobi 时平均训练 FLOPs 约为原尺寸 vanilla 的 8×；其 300B 大实验报告 73,047 GPU 小时。单潜步约加倍同骨干的 KV 缓存，原始位置长度不减并不意味着硬件容纳两倍批量。论文不评估机器人感知或控制。
- **补充证据**：5B SlimPajama 持续预训练、GSM8K 和 TruthfulQA 上的推理时扩展各有独立对照。附录 G 的 410M 多潜步在不同训练设置下报告 39.7%（0 步）与 44.9%（5 步）九项均值；不可外推为固定权重上任意加步稳定收获。

**对应 Wiki**：[PonderLM-2](../../wiki/entities/paper-ponderlm-2.md)
