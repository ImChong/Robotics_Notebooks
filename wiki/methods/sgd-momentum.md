---
type: method
tags: [deep-learning, optimization, momentum, sgd, training]
status: complete
updated: 2026-12-12
summary: "SGD Momentum 在梯度方向外叠加历史速度，平滑更新轨迹并加速沿一致方向的收敛，是深度网络训练的经典一阶加速技巧。"
related:
  - ./sgd.md
  - ./nesterov-momentum.md
  - ./adam.md
  - ./muon.md
  - ../concepts/deep-learning-foundations.md
  - ../concepts/feature-space-gradient-descent.md
  - ../comparisons/deep-learning-optimizers.md
sources:
  - ../../sources/papers/deep_learning_optimizers.md
  - ../../sources/books/udl_book.md
  - ../../sources/blogs/kexue_fm_momentum_feature_gradient_descent_11875.md
  - ../../sources/courses/toronto-nnml-lecture-6-optimization.md
original:
  - ../../sources/courses/toronto-nnml-lecture-6-optimization.md
---

# SGD Momentum（动量随机梯度下降）

**SGD Momentum**：在 [SGD](./sgd.md) 基础上维护速度向量 $v_t$，将当前梯度与历史速度加权叠加，使参数更新在 **一致梯度方向** 上加速、在 **振荡方向** 上相互抵消。

## 一句话定义

> 给梯度下降加上「惯性」——沿稳定下降方向越滚越快，在来回震荡的方向上被阻尼掉。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SGD | Stochastic Gradient Descent | 基础随机梯度下降 |
| HB | Heavy-ball Method | Polyak 1964 提出的动量方法 |
| EMA | Exponential Moving Average | 动量可视为梯度的指数滑动平均 |
| LR | Learning Rate | 步长 $\eta$ |
| $\mu$ | Momentum Coefficient | 动量系数，典型 0.9 |

## 为什么重要

经典动量记住以前的梯度，而不是过去的损失。相邻梯度长期同向时容易相加；振荡方向相邻梯度符号相反，贡献可能抵消。效果取决于步长和动量的相互作用。

## 核心原理

### 1. 更新规则（PyTorch 常用形式）

```mermaid
flowchart LR
  G["当前 mini-batch 梯度 g_t"] --> V["累积速度向量 v_{t+1} = mu * v_t + g_t<br/>(一致方向加速 · 振荡方向抵消)"]
  V --> T["更新权重 theta_{t+1} = theta_t - eta * v_{t+1}"]
```

$$
v_{t+1} = \mu v_t + g_t, \qquad \theta_{t+1} = \theta_t - \eta v_{t+1}
$$

其中 $g_t$ 为当前 mini-batch 梯度，$\mu \in [0,1)$ 为动量系数。等价地，速度是历史梯度的指数加权和（这里没有乘 $1-\mu$ 归一化）。

### 2. 为何有效

- **条件数大的损失曲面**：纯 SGD 在狭长山谷中 zig-zag；动量沿谷底方向累积速度，减少横向振荡。
- **随机梯度噪声**：动量低通滤波噪声，使轨迹更平滑。
- Sutskever et al. (2013) 把初始化与动量调度一起作为深度网络训练因素比较，不能把单个固定动量值当成普适定理。

### 3. 与 Nesterov 的区别

经典动量用 **当前位置** 的梯度；[Nesterov Momentum](./nesterov-momentum.md) 在 **前瞻位置** 评估梯度，凸优化理论收敛率更优。实践中二者常互换试验。

### 4. 特征层视角：动量作为在线回归解

对线性层 $Y=XW$，若希望参数更新诱导的特征变化 $X\Phi$ 逼近 **特征梯度** $\partial L/\partial Y$，可解 $\min_\Phi \|X\Phi-\partial L/\partial Y\|_F^2+\lambda\|\Phi\|_F^2$，对 $G=X^\top \partial L/\partial Y$ 与 $X^\top X$ 做 EMA 即得 **预条件动量** $Z^{-1}M$；标准 SGDM 是其 $\lambda\to\infty$ 或无预条件极限。该视角统一 Newton-Muon、[Muon](./muon.md) 与 DeltaMomentum——见 [Feature-Space Gradient Descent](../concepts/feature-space-gradient-descent.md)。

## 主要技术路线

- 纯 SGD 只用当前小批量梯度，普通动量积累历史方向；Nesterov 动量还区分梯度采样位置。
- 切换实现时应保持同一批量、采样顺序和调度，明确缓冲区存的是梯度还是参数步长。

## 优势与局限

| 优势 | 局限 |
|------|------|
| 显著加速 CNN/ResNet 等视觉模型训练 | 超参 $\mu$ 与 $\eta$ 需联合调节 |
| 实现极简，几乎无额外内存（一阶动量） | 对 Transformer 等大模型通常不如 AdamW |
| 与 SGD 学习率调度成熟配套 | 动量过大时可能 overshoot 极小值 |

## 工程实践

固定学习率、关闭其他修正时，可用短梯度序列核对按梯度记账和按实际参数步长记账是否等价；改变学习率时，旧速度包含旧学习率，而梯度缓冲区仍由当前学习率统一缩放，两种实现不能直接混为一谈。给模型恢复训练时保存优化器状态，否则重新初始化速度会改变短期轨迹。

### 在机器人中的典型应用

- **视觉 backbone 预训练**：ResNet、MobileNet 等 ImageNet 训练的经典配方 SGD + Momentum 0.9。
- **RL 早期实践**：部分 locomotion 工作用 Momentum SGD 训策略网络，现多被 Adam 取代。
- **Sim2Real 微调**：小学习率 + 动量可在预训练权重附近平稳微调感知模块。

## 关联页面

- [SGD](./sgd.md)
- [Nesterov Momentum](./nesterov-momentum.md)
- [Adam](./adam.md)
- [深度学习基础](../concepts/deep-learning-foundations.md)
- [Deep Learning Optimizers 对比](../comparisons/deep-learning-optimizers.md)
- [Feature-Space Gradient Descent](../concepts/feature-space-gradient-descent.md)
- [Muon](./muon.md)

## 参考来源

- [多伦多大学课程第 6 讲：方法与公式核对](../../sources/courses/toronto-nnml-lecture-6-optimization.md)

- [动量的新理解：逼近特征层面的梯度下降（kexue.fm/11875）](../../sources/blogs/kexue_fm_momentum_feature_gradient_descent_11875.md)
- [Deep Learning Optimizers 论文摘录](../../sources/papers/deep_learning_optimizers.md) — Polyak (1964)、Sutskever et al. (2013)
- [Understanding Deep Learning (Prince, 2023)](../../sources/books/udl_book.md)

## 推荐继续阅读

- [Sutskever et al., On the Importance of Initialization and Momentum in Deep Learning (ICML 2013)](https://proceedings.mlr.press/v28/sutskever13.html)
- [PyTorch torch.optim.SGD (momentum 参数)](https://pytorch.org/docs/stable/generated/torch.optim.SGD.html)
