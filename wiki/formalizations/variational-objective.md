---
type: formalization
tags: [math, machine-learning, reinforcement-learning, world-models, information-theory]
status: complete
updated: 2026-10-19
related:
  - ../concepts/latent-imagination.md
  - ../methods/model-based-rl.md
original: ../../sources/papers/kingma-vae-and-hafner-dreamer-elbo.md
sources:
  - ../../sources/papers/kingma-vae-and-hafner-dreamer-elbo.md
  - ../../sources/papers/rl_foundation_models.md
summary: "变分目标函数（Variational Objective）通过最大化证据下界（ELBO），实现了对复杂高维状态分布的有效近似，是世界模型中 RSSM 训练的核心数学基础。"
---

# Variational Objective (变分目标函数)

## 一句话定义

**变分目标**把难以直接计算的观测对数似然换成可优化的下界。训练通常最大化 ELBO，或以最小化负 ELBO 的形式实现，不能最小化 ELBO 本身。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Dreamer | Dreamer (World Models) | 在潜空间想象中训练的 MBRL 代表 |
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |

## 为什么重要

在世界模型里，编码器可以用观测估计潜状态，动态先验则必须在没有下一帧时给出潜状态预测。训练的变分目标把二者约束在同一个概率模型中；策略学习是否受益仍取决于任务、数据和模型误差。

## 核心原理：ELBO

假设观测为 $x$，隐变量为 $z$。我们希望最大化对数似然 $\log p(x)$，但这通常是不可计算的。通过引入近似后验分布 $q_\phi(z|x)$，我们可以推导出证据下界：

$$ \log p(x) \geq \mathbb{E}_{q_\phi(z|x)} [ \log p_\theta(x|z) ] - D_{KL} (q_\phi(z|x) \| p(z)) $$

其中：
- **重建项 (Reconstruction Term)**：给定隐变量后观测的期望对数似然；高值不保证逐像素完美恢复。
- **正则项 (KL Divergence)**：惩罚近似后验偏离先验。它与下界间隙不是同一个 KL：$\log p_\theta(x)-\mathrm{ELBO}=D_{\mathrm{KL}}(q_\phi(z|x)\|p_\theta(z|x))$。

## 在 RSSM / Dreamer 中的形式化

在时序预测模型中，变分目标函数扩展为：

$$ \mathcal{L}(\theta, \phi) = \sum_{t=1}^T \left( \underbrace{\mathbb{E}_{q_\phi} [ \log p_\theta(o_t | \hat{s}_t) ]}_{\text{观测重建}} + \underbrace{\mathbb{E}_{q_\phi} [ \log p_\theta(r_t | \hat{s}_t) ]}_{\text{奖励预测}} - \beta \underbrace{D_{KL} (q_\phi(s_t | s_{t-1}, a_{t-1}, o_t) \| p_\theta(s_t | s_{t-1}, a_{t-1}))}_{\text{跨时域一致性}} \right) $$

### 核心机制：
- **后验 (Posterior)**：看到了真实观测 $o_t$ 后的状态估计。
- **先验 (Prior)**：仅根据历史和动作进行的“盲目”预测。
- **KL 散度最小化**：强制“梦境（先验）”尽可能地逼近“现实（后验）”。它给先验与后验的分布差惩罚，不证明潜空间策略的闭环可靠或真机迁移。

## 信息论视角

KL 项可从压缩角度理解，但重建目标自身也可能保留背景；是否忽略干扰是实验问题，不是 ELBO 保证。

## 机制/计算流程图

```mermaid
flowchart LR
    A["历史状态 s_{t-1} + 动作 a_{t-1}"] --> B["先验预测 Prior: p_theta(s_t | s_{t-1}, a_{t-1})"]
    C["当前真实观测 o_t"] --> D["后验推断 Posterior: q_phi(s_t | s_{t-1}, a_{t-1}, o_t)"]
    B --> E["KL 正则项: 最小化 D_KL(Posterior || Prior) 使梦境逼近现实"]
    D --> E
    D --> F["重建与预测头: 最大化观测重建 log p_theta(o_t|s_hat_t) 与奖励预测 log p_theta(r_t|s_hat_t)"]
    E --> G["ELBO 风格的 RSSM 优化 -> 为潜空间 rollout 提供先验 (Dreamer)"]
    F --> G
```

## 工程实践：Dreamer v1 源码

固定版本将 KL 先取均值，再应用 free-nats 下限，以 KL 加权值减去各观测头的平均对数似然作为模型损失；这不是逐样本 KL 截断。论文 §5.1 的像素重建路线与代码匹配，不把 DreamerV2/V3 的配方写回 v1。

```mermaid
sequenceDiagram
    participant Data as replay 批次
    participant Train as Dreamer._train
    participant RSSM as dynamics.observe
    participant Heads as 图像／奖励等预测头
    Data->>Train: 观测、动作、奖励
    Train->>RSSM: 编码观测与动作
    RSSM-->>Train: posterior 和 prior
    Train->>Heads: 后验特征
    Heads-->>Train: 观测和奖励的对数似然
    Train->>Train: mean KL，再取 free-nats 下限，组装 model_loss
```

## 局限

使用多个预测头、KL 权重或截断后，是具体算法的训练代理目标；不要默认它仍等于朴素边缘对数似然的精确 ELBO。图仅为静态核对，未运行训练。

## 关联页面
- [Latent Imagination (潜空间想象)](../concepts/latent-imagination.md)
- [Model-Based RL](../methods/model-based-rl.md)
- [Action Tokenization](./vla-tokenization.md)

## 参考来源

- [本页一手核对归档](../../sources/papers/kingma-vae-and-hafner-dreamer-elbo.md)
- Kingma, D. P., & Welling, M. (2013). *Auto-Encoding Variational Bayes*.
- Hafner, D., et al. (2019). *Dream to Control*.

## 推荐继续阅读

- [Dreamer 论文及独立节点](../entities/paper-dreamer-latent-imagination.md)
- [生成式模型基础](./generative-foundations.md)
