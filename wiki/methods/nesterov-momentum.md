---
type: method
tags: [deep-learning, optimization, nesterov, momentum, sgd, training]
status: complete
updated: 2026-12-12
summary: "Nesterov 动量在更新前先沿动量方向前瞻一步再取梯度，在凸优化中达到更优收敛率，是经典动量的理论加强版。"
related:
  - ./sgd-momentum.md
  - ./sgd.md
  - ./adam.md
  - ../comparisons/deep-learning-optimizers.md
sources:
  - ../../sources/papers/deep_learning_optimizers.md
  - ../../sources/books/udl_book.md
  - ../../sources/courses/toronto-nnml-lecture-6-optimization.md
original:
  - ../../sources/courses/toronto-nnml-lecture-6-optimization.md
---

# Nesterov Momentum（Nesterov 加速梯度）

**Nesterov Accelerated Gradient（NAG）**：在施加动量更新 **之前**，先沿当前速度方向做一步「前瞻」，在 **前瞻点** 计算梯度。相比经典 [SGD Momentum](./sgd-momentum.md)，能更早感知即将到来的曲率变化，在凸优化中达到 $O(1/k^2)$ 收敛率；与 [深度学习基础](../concepts/deep-learning-foundations.md) 中的优化训练章节衔接。

## 一句话定义

> 先「往前看一眼」再决定往哪走——用前瞻梯度修正动量，比标准动量更善于在弯曲曲面上刹车。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| NAG | Nesterov Accelerated Gradient | Nesterov 1983 提出的加速梯度法 |
| SGD | Stochastic Gradient Descent | 底层仍为随机梯度估计 |
| HB | Heavy-ball Method | 经典动量，无前瞻 |
| LR | Learning Rate | 步长 $\eta$ |
| $\mu$ | Momentum Coefficient | 动量系数 |

## 为什么重要

如果动量已把参数推向某个位置，在该位置看梯度，可能更及时地发现越过谷底后应当反向修正。它与经典动量的主要差异是梯度的取点，不是多做一次反向传播。

## 核心原理

### 1. 更新规则（常见等价写法）

```mermaid
flowchart LR
  T["当前权重 theta_t & 速度 v_t"] --> LA["1. 沿动量先做前瞻<br/>theta_look = theta_t - eta * mu * v_t"]
  LA --> G["2. 在前瞻点求梯度<br/>g_t = grad f(theta_look)"]
  G --> V["3. 更新速度 v_{t+1} = mu * v_t + g_t"]
  V --> P["4. 更新参数 theta_{t+1} = theta_t - eta * v_{t+1}"]
```

先计算前瞻梯度 $g_t = \nabla f(\theta_t - \eta\mu v_t)$，再更新：

$$
v_{t+1} = \mu v_t + g_t, \qquad \theta_{t+1} = \theta_t - \eta v_{t+1}
$$

或合并为「先动量半步、再梯度修正」的两步形式。PyTorch `SGD(nesterov=True)` 在 `momentum>0` 时启用此变体。

### 2. 与经典动量的直觉差异

| | 经典 Momentum | Nesterov |
|---|--------------|----------|
| 梯度取点 | 当前 $\theta_t$ | 前瞻 $\theta_t - \eta\mu v_t$ |
| 光滑凸理论 | 经典动量的保证依赖条件与参数 | 特定 NAG 步长与动量序列可达 $O(1/k^2)$，非任意固定动量 |
| 非凸深度网络 | 广泛使用 | 有时略优，差异因任务而异 |

### 3. 实践要点

Sutskever et al. (2013) 在 RNN 上报告 Nesterov 与经典动量互有胜负；实验会调动量调度及学习率；不能据此给 RNN 固定通用的 $\mu$。深度非凸情形下理论优势不一定转化为稳定增益。

## 主要技术路线

- 对照普通动量和 Nesterov 前瞻两条路线。前者用当前位置梯度，后者从前瞻位置计算或用重参数化等价实现。
- 如果旧配方使用框架内置实现，比较时固定缓冲区初始化、学习率日程与权重衰减位置。

## 优势与局限

| 优势 | 局限 |
|------|------|
| 凸优化理论最优一阶收敛率之一 | 非凸深度网络增益不稳定 |
| 实现成本与经典动量相同 | 仍需手动学习率调度 |
| 在部分 RNN/CNN 任务上收敛更快 | 大模型时代多被 Adam/AdamW 取代 |

## 工程实践

手算验证时先固定步长并写清速度缓冲区的单位和状态索引。现代框架可在重参数化后把前瞻写成对当前梯度和旧缓冲区的组合，不必真的为一个批次前后各算一次梯度。改变学习率时更不能混用两种递推。

### 在机器人中的典型应用

- **早期序列模型训练**：RNN 策略或时序编码器曾用 Nesterov SGD。
- **小规模网络原型**：调参预算有限时，Nesterov 是低成本尝试项。
- **与 Adam 对比基线**：论文消融中作为「一阶加速 SGD」对照组。

## 关联页面

- [SGD Momentum](./sgd-momentum.md)
- [SGD](./sgd.md)
- [Adam](./adam.md)
- [Deep Learning Optimizers 对比](../comparisons/deep-learning-optimizers.md)

## 参考来源

- [多伦多大学课程第 6 讲：方法与公式核对](../../sources/courses/toronto-nnml-lecture-6-optimization.md)

- [Deep Learning Optimizers 论文摘录](../../sources/papers/deep_learning_optimizers.md) — Nesterov (1983)、Sutskever et al. (2013)
- [Understanding Deep Learning (Prince, 2023)](../../sources/books/udl_book.md)

## 推荐继续阅读

- [Nesterov, A method for unconstrained convex minimization (1983)](https://doi.org/10.1016/0273-0979(83)90028-3)
- [PyTorch SGD nesterov 参数说明](https://pytorch.org/docs/stable/generated/torch.optim.SGD.html)
