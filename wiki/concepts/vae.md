---
type: concept
tags: [vae, generative-model, variational-inference, latent-space]
status: complete
updated: 2026-12-18
summary: "VAE（变分自编码器）通过编码器参数化近似后验 q_φ(z|x)、重参数化技巧与 ELBO 优化，将隐变量压缩进可从先验采样的连续潜空间。"
related:
  - ./autoencoder.md
  - ../formalizations/generative-foundations.md
  - ./latent-imagination.md
  - ./diffusion-model.md
  - ../overview/ai-architecture-map.md
sources:
  - ../../sources/papers/kingma_vae_arxiv_1312_6114.md
original: ../../sources/papers/kingma_vae_arxiv_1312_6114.md
---

# 变分自编码器（VAE）| Variational Autoencoder

## 一句话定义

**VAE（变分自编码器）** 是基于随机变分推断的生成式潜变量模型：编码器输出近似后验分布 $q_\phi(z|x)$ 的参数，通过重参数化采样后由解码器 $p_\theta(x|z)$ 重建，并以 **ELBO（证据下界）** 联合约束重建质量与先验对齐。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VAE | Variational Autoencoder | 变分自编码器，带先验约束与随机采样的编码–解码生成模型 |
| ELBO | Evidence Lower Bound | 边缘对数似然的可优化变分下界（重建项减 KL 散度） |
| KL | Kullback–Leibler Divergence | 度量近似后验 $q_\phi(z|x)$ 与先验 $p(z)$ 偏离程度的惩罚项 |
| RSSM | Recurrent State-Space Model | Dreamer 类潜空间世界模型中结合确定性与随机隐状态的 VAE 演进结构 |

## 为什么重要

- **让连续潜变量变分推断可扩展到大规模数据**：[Kingma & Welling (arXiv:1312.6114)](https://arxiv.org/abs/1312.6114) 提出使用识别模型（编码器）摊销后验推断，并用重参数化估计器使随机梯度下降可以直接反向传播穿过潜变量采样。
- **从“压缩器”变成“可采样生成模型”**：普通确定性 [自编码器（AE）](./autoencoder.md) 仅学输入到隐码的映射，潜空间往往存在无定义空洞；VAE 借助先验 $p(z)$（常取标准正态 $\mathcal{N}(0, I)$）使潜空间连续且支持直接采样与插值。
- **机器人与世界模型的基础模块**：在潜空间世界模型（如 RSSM/Dreamer 家族）、视频/图像扩散模型的潜空间压缩器以及平滑动作流形生成中，VAE 承担着把高维视觉观测或轨迹压入紧凑潜表征的角色。

## 核心机制

1. **目标函数（ELBO）**：最大化边缘似然 $\log p_\theta(x)$ 的下界：
   $$
   \mathcal{L}(\theta, \phi; x) = \mathbb{E}_{q_\phi(z|x)}[\log p_\theta(x|z)] - D_{\mathrm{KL}}\!\left(q_\phi(z|x)\,\|\,p(z)\right)
   $$
   第一项推动解码器从潜变量准确重建输入，第二项把编码器输出的近似后验拉向先验 $p(z)$。
2. **重参数化技巧（Reparameterization Trick）**：不直接对随机节点 $z \sim q_\phi(z|x)$ 采样，而是引入独立噪声 $\epsilon \sim \mathcal{N}(0, I)$，令 $z = \mu_\phi(x) + \sigma_\phi(x) \odot \epsilon$，将随机性剥离出梯度路径，使 $\nabla_\phi$ 可通过反向传播高效计算。

```mermaid
flowchart LR
  X["输入观测 x"] --> E["编码器 q_φ(z|x) 输出 μ, σ"]
  EPS["独立噪声 ε ~ N(0, I)"] --> R["重参数化 z = μ + σ ⊙ ε"]
  E --> R
  R --> D["解码器 p_θ(x|z)"]
  D --> XH["重建 x̂（重建损失）"]
  E --> KL["KL(q_φ(z|x) || p(z)) 正则"]
```

## 与 Autoencoder 的区别

| 维度 | 确定性自编码器（[AE](./autoencoder.md)） | 变分自编码器（VAE） |
|------|------------------------------------------|---------------------|
| 潜变量形式 | 确定性向量 $z = f_\phi(x)$ | 概率分布 $q_\phi(z\|x) = \mathcal{N}(\mu_\phi(x), \operatorname{diag}(\sigma_\phi^2(x)))$ |
| 训练目标 | 纯重建损失（如 $L_2$/$L_1$） | ELBO = 重建对数似然 − $D_{\mathrm{KL}}(q_\phi(z\|x)\,\|\,p(z))$ |
| 潜空间性质 | 无先验约束，可能出现采样空洞 | 受先验约束，支持从 $p(z)$ 直接采样与连续插值 |
| 典型用途 | 降维、去噪、特征提取 | 潜空间生成、世界模型观测压缩、条件动作流形 |

## 工程实践

- **KL 退火与容量控制**：训练世界模型（如 RSSM）或条件动作 VAE 时，通常在训练初期采用较小的 KL 权重并逐步退火（KL annealing），防止编码器过早坍缩到先验。
- **表征与生成分工**：仅需判别特征时优先选用确定性 AE 或自监督视觉骨干；需要高保真多模态动作/图像采样时，常把 VAE 作为潜空间编码器并与 [扩散模型](./diffusion-model.md) 或流匹配联合使用。

## 局限与风险

- **重建均值模糊**：像素级 $L_2$/高斯似然假设下，VAE 倾向于输出多模态预测的均值，细粒度纹理不如 [扩散模型](./diffusion-model.md) 锐利。
- **后验坍缩（Posterior Collapse）**：当解码器容量过强或 KL 权重过大时，模型可能忽略潜变量 $z$ 而使 $q_\phi(z|x) \approx p(z)$，需要 KL 退火或自由比特（free bits）等技巧缓解。
- **ELBO–重建权衡**：过强 KL 正则损害重建保真度，过弱则退化为确定性自编码器、丧失先验可采样性。

## 关联页面

- [Autoencoder / VAE（自编码器总览与对照）](./autoencoder.md)
- [生成式模型基础](../formalizations/generative-foundations.md)
- [潜空间想象](./latent-imagination.md)
- [扩散模型](./diffusion-model.md)
- [AI 架构地图](../overview/ai-architecture-map.md)

## 参考来源

- [Kingma & Welling, Auto-Encoding Variational Bayes (arXiv:1312.6114)](https://arxiv.org/abs/1312.6114)
- [VAE：变分自编码贝叶斯归档笔记](../../sources/papers/kingma_vae_arxiv_1312_6114.md)

## 推荐继续阅读

- [Understanding Deep Learning — VAEs](https://udlbook.github.io/udlbook/)
- [Autoencoder / VAE（自编码器总览与对照）](./autoencoder.md)
