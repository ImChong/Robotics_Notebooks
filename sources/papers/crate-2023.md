# White-Box Transformers via Sparse Rate Reduction

- **类型：** paper
- **作者：** Yaodong Yu、Sam Buchanan、Druv Pai、Tianzhe Chu、Ziyang Wu、Shengbang Tong、Benjamin D. Haeffele、Yi Ma
- **机构：** 加州大学伯克利分校（UC Berkeley）、丰田芝加哥技术研究院（TTIC）、约翰斯·霍普金斯大学（Johns Hopkins University）
- **论文：** <https://arxiv.org/abs/2306.01129>
- **正式发表：** NeurIPS 2023, Advances in Neural Information Processing Systems 36 (Main Conference Track)
- **会议页：** <https://papers.nips.cc/paper_files/paper/2023/hash/1e118ba9ee76c20df728b42a35fb4704-Abstract-Conference.html>
- **PDF（含附录）：** <https://papers.nips.cc/paper_files/paper/2023/file/1e118ba9ee76c20df728b42a35fb4704-Paper-Conference.pdf>
- **代码：** <https://github.com/Ma-Lab-Berkeley/CRATE>
- **核对日期：** 2026-12-24
- **核对范围：** 会议 36 页 PDF，§1–4，参考文献 [1]–[81]，附录 A.1–A.3.1（推导与条件）、B.1–B.7（训练、算法 1–3、逐层分析、消融及转移），图 1–12 图注、表 1–5；以会议版为准，非 2023 年 11 月 journal-length overview。未逐像素复核热力图或复跑训练。
- **通读：** 已完成

## 论证与数字

- §2.1：对单个样本的 N 个 d 维 token，整体率 R 由 logdet 估算，Rc 以 K 个已学习子空间基 Uₖ 的投影编码率之和定义（式 8），从 MCR² 的已知/伪分组转为 token 局部结构、无须显式类标签的率函数。最大化 R−Rc−λ||Z||₀；训练学习映射、每层近似优化表征，不等价于直接优化这个损失。
- §2.2/A.1：N=1，零均值混合高斯与独立各向同性噪声，Tweedie 公式将条件均值写为输入加 σ² score；在 πᵢ det(Mᵢ) 一致、σ 小于非零特征值尺度的条件下近似为按投影能量 softmax 加权各子空间投影。Approximation 2 是近似；非对任意 token 联合分布的精确推导。
- §2.3/A.2：Rc 梯度含每个投影 Gram 矩阵的逆；一阶 Neumann 展开、softmax 相似性替代、ΣUₖUₖᵀZ≈Z（单位列范数、近不相干子空间、token 近似落在并集）给出 MSSA 更新。Q=K=V=Uₖᵀ，非普通独立 Q/K/V。Rc 是压缩项，不是语言模型注意力权重的语义证明。
- §2.4/A.3：以近正交字典 D 近似保持 R 做稀疏重编码，放松成 LASSO 加非负约束，一步 ISTA，ReLU 阈值；附录的 majorization-minimization 给出在单位列范数、正交列等条件下的替代（式 92）及 Hessian 范数上界 9α/4（Lemma 6）。作者明确主文 LASSO 连接是启发式、全局最优分析超范围。
- §2.5：MSSA 残差后接 ISTA，每层学习新的子空间参数和字典。附录 B.1 实装常规独立可学习投影 W 代替理论组合（式 115）；Algorithm 1–3 给出图像 patch、CLS、分类头、PreNorm 以及共享 QKV。后向训练使用 CE；逐层 Rc 与非零比例在大多数层改善，最后分类层可混合特征，不是逐层单调定理或正交硬约束。
- Table 1（ImageNet-1K 预训练 150 epochs）：CRATE-T/S/B/L 参数量 6.09/13.12/22.80/77.64M，top-1 66.7/69.2/70.8/71.3%；ViT-T/S 5.72/22.05M，71.5/72.4%。正文写 Base 22.08M、表 1 与 5 写 22.80M，以表为准并标记差异。Base CIFAR10/100 96.8/82.7%；Flowers 88.7%，Pets 85.3%。Table 5 ImageNet-21K 预训练后 Base 80.2% vs ViT-B 83.9%，22.8M vs 86M，不等于更高准确率。
- B.1: 1K 训练 Lion、lr 2.4e−4、batch 2048、wd 0.5、5 warmup epochs，150 epochs；Base 约 240s/epoch（16×A100 40GB，总计约 160 GPU-hours）；微调 AdamW/batch 512/lr 5e−5。B.3 η=0.5 时 66.7%，默认 0.1 时 70.8%；300 epoch 70.9%。Table 3 直接理论 MSSA 63.3%，式 92 稀疏步 68.6%（默认 70.8%）。B.5 signed soft-threshold λ=10 对默认 ReLU 67.6% vs 70.8%，不同设置不证明 ReLU 理论普适优越。B.7 预训练 ViT 非零比例/压缩率对照依其度量。
- 会议版无机器人控制、3D 重建或动作推理实验。后续 CPAL segmentation、ICLR MAE、arXiv 2311.13110 综述及 CRATE-alpha 是独立工作，不能归为 2023 会议原结果。

对应 [知识实体](../../wiki/entities/paper-crate.md) · [官方源码](../repos/crate.md) · [MCR² 前作](mcr2-2020.md)。
