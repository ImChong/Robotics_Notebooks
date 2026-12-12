---
type: formalization
status: complete
summary: "生成式模型基础描述通过学习数据分布生成新样本的概率建模框架，是 Diffusion Policy、世界模型和轨迹生成方法的数学底座。"
description: 通过学习数据的底层分布来生成新样本的一类概率模型，包括 GANs, VAEs, Normalizing Flows 和 Diffusion Models。
updated: 2026-09-21
original: ../../sources/papers/generative-foundations-four-originals.md
sources:
  - ../../sources/papers/generative-foundations-four-originals.md
---

# 生成式模型基础 (Generative Foundations)

## 一句话定义

生成式模型学习采样过程或显式概率模型，用来生成与训练分布相符的新样本。GAN、VAE、正规化流和扩散的训练信号与采样步骤不同。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VAE | Variational Autoencoder | 变分自编码器，学习隐变量生成表示 |
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |
| Manipulation | Robot Manipulation | 抓取、移动、操作物体的任务总称 |
| GAN | Generative Adversarial Network | 通过生成器和判别器对抗来训练 |
| NF | Normalizing Flow | 用双射与 Jacobian 计算密度 |
| DDPM | Denoising Diffusion Probabilistic Model | 用前向加噪和学习的逆向链生成 |
| ELBO | Evidence Lower Bound | 潜变量模型的证据下界 |

## 为什么重要

若需要算密度、在控制周期内快速采样，或给动作生成加视觉条件，不应因都叫「生成式」而选相同结构。比较前先确定部署是一步生成、迭代采样，还是后文所说的潜空间展开。

## 核心原理：数学表达

生成式模型的目标是学习或近似真实数据分布 $p_{data}(\mathbf{x})$。

对于潜变量模型（如 VAE），其变分下界（ELBO）为：
$$\mathcal{L}(\theta, \phi; \mathbf{x}) = \mathbb{E}_{q_\phi(\mathbf{z}|\mathbf{x})}[\log p_\theta(\mathbf{x}|\mathbf{z})] - D_{KL}(q_\phi(\mathbf{z}|\mathbf{x}) || p(\mathbf{z}))$$

对于扩散模型，其逆向过程可建模为：
$$p_\theta(\mathbf{x}_{t-1}|\mathbf{x}_t) = \mathcal{N}(\mathbf{x}_{t-1}; \mu_\theta(\mathbf{x}_t, t), \Sigma_\theta(\mathbf{x}_t, t))$$

## 核心模型类别

### 1. 变分自编码器 (VAEs)
通过变分推断学习潜空间（Latent Space）分布。
- **核心**: 证据下界 (ELBO) 的最大化。
- **优点**: 可用连续潜变量实现表征学习；可解释性并不由 ELBO 保证。

### 2. 生成对抗网络 (GANs)
通过博弈论的方法，生成器与判别器相互对抗。
- **核心**: 极小极大博弈 (Minimax Game)。
- **应用**: 高质量图像生成、Sim2Real 中的视觉迁移。

### 3. 正规化流（Normalizing Flow）

Real NVP 的双射 $z=f_\theta(x)$ 把数据映到易采样的基分布，变换公式给出 $\log p_X(x)=\log p_Z(f_\theta(x))+\log|\det J_{f_\theta}(x)|$。仿射耦合只修改一组坐标，另一组不变，令 Jacobian 呈三角形；在生成时再逆转变换。边缘似然可计算，不等于所有维度都可以任意降维或无损条件变换。

### 4. 扩散模型 (Diffusion Models)
通过向数据添加噪声并学习逆向去噪过程来生成数据。
- **核心**: 迭代去噪分数匹配 (Iterative Denoising Score Matching)。
- **应用**: [Diffusion Policy](../methods/diffusion-policy.md) 已成为目前机器人操作（Manipulation）领域的主流方法。
- **工程直觉**: [扩散模型（概念）](../concepts/diffusion-model.md) — DDPM 前向/逆向、U-Net/LDM/DiT 与采样器权衡（human five 入门长文归纳）

## 工程实践：在机器人中的应用

- **轨迹生成 (Trajectory Generation)**: 扩散可表达多模态动作序列；平滑性、动作有效性与延迟要单独测量。
- **环境建模 (World Models)**: 利用 VAE 或 GANs 学习环境的潜空间表征，在潜空间内进行规划（如 Dreamer）。
- **触觉模拟 (Tactile Simulation)**: 生成逼真触觉传感器数据。

## 机制/计算流程图

```mermaid
flowchart TD
    A["目标: 学习真实数据分布 p_data(x) 生成新样本"] --> B1["VAE: 编码器 q_phi(z|x) 与解码器 p_theta(x|z) 最大化 ELBO (重建 - KL)"]
    A --> B2["GAN: 生成器与判别器进行极小极大 (Minimax) 对抗博弈"]
    A --> B3["Diffusion Models: 前向加噪 + 逆向迭代去噪 p_theta(x_{t-1}|x_t)"]
    A --> B4["正规化流: 可逆耦合训练密度，生成时反向求值"]
    B1 --> C["机器人潜空间世界模型 (如 Dreamer) 与表征学习"]
    B2 --> D["Sim2Real 视觉迁移与触觉数据模拟"]
    B3 --> E["机器人多模态动作与轨迹生成 (如 Diffusion Policy)"]
```

## 局限

GAN 的对抗目标并不自动提供可用的归一化似然，理论均衡也不等于实际优化收敛；VAE 的下界松紧取决于近似后验；正规化流要为可逆结构付出限制；DDPM 原始采样需要多步网络求值。四篇原论文的图像实验不是机器人闭环结果，图示只描述算法，不对应某个机器人源码路径。

## 关联页面
- [AI 架构地图](../overview/ai-architecture-map.md)
- [Autoencoder / VAE](../concepts/autoencoder.md)
- [GAN](../concepts/generative-adversarial-network.md)
- [DiT](../concepts/diffusion-transformer.md)
- [扩散模型（概念）](../concepts/diffusion-model.md)
- [Diffusion Policy](../methods/diffusion-policy.md)
- [潜空间想象 (Latent Imagination)](../concepts/latent-imagination.md)
- [生成式世界模型](../methods/generative-world-models.md)

## 参考来源

- [本页一手核对归档](../../sources/papers/generative-foundations-four-originals.md)
- [Understanding Deep Learning (Prince, 2023)](../../sources/books/udl_book.md)
- [VAE（arXiv:1312.6114）](../../sources/papers/kingma_vae_arxiv_1312_6114.md)
- [GAN（arXiv:1406.2661）](../../sources/papers/goodfellow_gan_arxiv_1406_2661.md)
- [AI 架构地图一手论文簇](../../sources/papers/ai_architecture_foundations.md)

## 推荐继续阅读
- [Generative Deep Learning (David Foster)](https://www.oreilly.com/library/view/generative-deep-learning/9781098134174/)
