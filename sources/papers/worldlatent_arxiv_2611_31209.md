# WorldLatent: A Unified 4D Latent Space for World Perception and Generation

- **类型：** arXiv 预印本
- **原文：** [arXiv:2611.31209v1](https://arxiv.org/abs/2611.31209v1) · [HTML](https://arxiv.org/html/2611.31209v1) · [PDF](https://arxiv.org/pdf/2611.31209v1)
- **项目页：** [WorldLatent](https://worldlatent.github.io/) · [项目页归档](../sites/worldlatent.md)
- **作者：** Jingxi Chen、Yujia Chen、Cornelia Fermüller、Yiannis Aloimonos、Wen-Sheng Chu、Du Tran
- **机构：** 马里兰大学学院公园分校、谷歌；首作者在谷歌实习期间完成工作。
- **版本日期：** 2026-11-23
- **核对范围：** v1 正文 §§1–5、图 1–6、表 1–4，以及附录 A–C（数据、训练、采样与附加示例；表 5 和图 7–10）。
- **通读：** 已完成

## 方法与训练事实

- 四路像素对齐张量：RGB、深度、Plücker 射线方向与射线矩。WorldVAE 用四个 Wan VAE 编码器、跨模态 DPT 聚合与四个解码器，将其融合到一个 32 通道潜变量。训练从 Wan2.1 VAE 初始化后冻结编码器，更新解码器和融合模块。监督含各模态重建、LPIPS、深度梯度、反投影点图与 KL 正则。
- 冻结 WorldVAE 后，全参微调 Wan2.1-T2V-14B。RGB、空视觉条件加文本、深度加文本三类输入都补全完整潜变量，同一去噪损失训练。按附录 B，每次迭代以 0.25、0.45、0.30 概率分别采样感知、文本生成与深度重渲染。
- 论文报告约 140 万段 17 帧片段、22 个来源；真实视频池采样占 79.4%，带 3D/4D 标签池占 20.6%。DA3-Giant 给真实视频及部分扫描数据补深度与相机伪标签。14B 使用 256 个 32 GB TPU 加速器训练 108k 步；这不是推理硬件要求。发布演示所对应的规格为 17 帧、512×512。

## 评测解读

- 表 1：同为 5,120 个 DiT token 的 WorldVAE（潜张量 5×64×64×32）与 RGB-only VAE（16 通道），不能据此认为画质相等，RGB 重建 PSNR 为 32.23 对 35.13 dB。表 1 对照是把三组 token 序列接长，与表 4b 的 64 通道串接消融不同。
- 表 2：在论文定义的尺度/偏移对齐协议下进行零样本评测；模型本身不做测试时全局优化。8 次去噪的 WorldLatent-14B 在 Sintel 的 δ₁ 为 0.769（DA3-Giant 0.763），但 AbsRel 为 0.247（DA3-Giant 0.194）；相机 AUC@30 分别为 0.701 与 0.704。Bonn 和 ScanNet 的结果与部分专精模型接近而非全面领先。
- 表 3：55 个留出的片段/提示对。14B 文本生成的相机旋转量 30.45°、VBench 动态度 0.964，对照 Wan 基座为 0.99°、0.400；CLIP-T 反而从基座 0.264 变为 0.243。生成 Warp/Drift 为 0.0228/0.0112，参考实拍为 0.0220/0.0130；不是超越基座全部指标。深度条件重渲染的输入可以取自同一模型刚预测的深度。
- 图 6 的线性投影显示同深度、不同文本在所示重渲染案例上外观子空间变化明显、正交子空间近似不变，不等价于严格几何不变约束。表 4 的 1.3B 等预算消融仍见单任务指标让步。

## 对 wiki 的映射

- [WorldLatent 论文节点](../../wiki/entities/paper-worldlatent.md) — 共享表示、三类任务与可复现边界。
