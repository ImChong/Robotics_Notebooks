# Latent Forcing: Reordering the Diffusion Trajectory for Pixel-Space Image Generation

- **作者：** Alan Baade、Eric Ryan Chan、Kyle Sargent、Changan Chen、Justin Johnson、Ehsan Adeli、Li Fei-Fei。
- **发表：** ICML 2026，PMLR 306:4694–4707；预印本于 2026-02-11 提交。
- **原文：** [会议定稿入口](https://proceedings.mlr.press/v306/baade26a.html) · [PDF](https://raw.githubusercontent.com/mlresearch/v306/main/assets/baade26a/baade26a.pdf) · [arXiv:2602.11401](https://arxiv.org/abs/2602.11401)。
- **通读：** 已完成
- **核对范围：** 会议定稿 §1–6、附录 A.1–A.3；重点核对双时间变量、级联与多调度、引导设置及表 9–11。未运行训练或评测。
- **知识节点：** [Latent Forcing](../../wiki/entities/paper-latent-forcing.md)。

先生成语义表征，再生成像素；两个去噪状态属于同一个生成模型，最终保留像素而非使用独立解码器。定稿表 11 的 ImageNet 256×256 对照中，465M、200 epoch 的 LF-DiT-L 比 459M、200 epoch 的 JiT-L 取得更低的 FID-50K（引导 2.48 对 2.79，无引导 7.20 对 16.21）；不应把这个结果外推为所有像素或潜空间扩散模型第一。
