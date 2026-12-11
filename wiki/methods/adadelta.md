---
type: method
tags: [deep-learning, optimization, adadelta, adaptive, training]
status: complete
updated: 2026-12-12
summary: "Adadelta 用梯度更新量与参数更新量的 RMS 之比自适应缩放步长，无需手动全局学习率，是 Adagrad 的改进变体。"
related:
  - ./adagrad.md
  - ./rmsprop.md
  - ./adam.md
  - ./sgd.md
  - ../comparisons/deep-learning-optimizers.md
sources:
  - ../../sources/papers/deep_learning_optimizers.md
  - ../../sources/books/udl_book.md
  - ../../sources/papers/adadelta-arxiv-1212-5701v1.md
original:
  - ../../sources/papers/adadelta-arxiv-1212-5701v1.md
---

# Adadelta（Adaptive Delta）

**Adadelta**：同时维护 **梯度平方的 EMA** 与 **参数更新量平方的 EMA**，用二者 RMS 之比确定每步缩放因子，**原始算法取消显式全局学习率 $\eta$**，在 [Adagrad](./adagrad.md) 框架下缓解学习率消失；与 [深度学习基础](../concepts/deep-learning-foundations.md) 训练模型章节中的自适应方法并列。

## 一句话定义

> 用「过去参数挪了多远」对比「当前梯度有多大」来决定这一步走多远——自带步长尺度，不用手调学习率。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Adadelta | Adaptive Learning Rate Method | Zeiler 2012 提出 |
| RMS | Root Mean Square | 对历史量做均方根归一化 |
| EMA | Exponential Moving Average | 衰减窗口，超参 $\rho$ 典型 0.95 |
| SGD | Stochastic Gradient Descent | 需手动 LR 的对照 |
| MNIST | Modified National Institute of Standards and Technology | 论文中的手写数字分类数据集 |

## 为什么重要

全局步长不能反映不同参数坐标的梯度尺度，而 Adagrad 的分母会持续累积。Adadelta 改用近期梯度统计，并用过去的参数更新幅度给步长定标。

## 核心原理

### 1. 更新规则（概念形式）

```mermaid
flowchart LR
  G["当前梯度 g_t"] --> EG["梯度平方 EMA: E[g^2]_t"]
  U["历史更新 RMS: E[dtheta^2]_{t-1}"] --> R["步长比 = sqrt(E[dtheta^2]_{t-1} + eps) / sqrt(E[g^2]_t + eps)"]
  EG --> R
  G --> R
  R --> D["更新量 dtheta_t -> 参数 theta_{t+1} & 更新 E[dtheta^2]_t"]
```

维护 $E[g^2]_t$（梯度平方 EMA）与 $E[\Delta\theta^2]_t$（更新量平方 EMA）：

$$
\Delta\theta_t = - \frac{\sqrt{E[\Delta\theta^2]_{t-1} + \epsilon}}{\sqrt{E[g^2]_t + \epsilon}} \odot g_t, \qquad
\theta_{t+1} = \theta_t + \Delta\theta_t
$$

步长由 **历史更新幅度** 自动标定，无需外部 $\eta$。

### 2. 设计动机

- 继承 Adagrad 的 per-parameter 自适应思想。
- 用更新量 RMS 作为「单位尺度」，避免 $G_t$ 无限增长。
- Zeiler (2012) 报告了 MNIST 手写数字分类和英语语音帧分类；50 轮 MNIST 曲线里，调参后的动量对照后期优于 Adadelta。

### 3. 与 RMSProp / Adam 的关系

| 方法 | 全局 LR | 一阶动量 | 二阶归一化 |
|------|---------|---------|-----------|
| RMSProp | 需要 $\eta$ | 无 | $g^2$ EMA |
| Adadelta | **不需要** | 无 | $g^2$ 与 $\Delta\theta^2$ 之比 |
| Adam | 需要 $\eta$ | 有 | $g^2$ EMA + 偏差校正 |

## 主要技术路线

- 需自适应步长且希望降低对初始全局步长的依赖时，可与 Adagrad 的累积平方梯度和 RMSProp 的指数平均作受控比较。Adadelta 两套滑动统计须一起保存、恢复。
- 若训练配方固定了现用优化器，先做单变量消融，不额外改变数据、网络或学习率调度。

## 优势与局限

| 优势 | 局限 |
|------|------|
| 省去全局学习率搜索 | 超参 $\rho$、$\epsilon$ 仍影响收敛 |
| 训练初期更稳健 | 大模型时代极少作为默认 |
| 概念上优雅地闭合自适应尺度 | 机器人 RL 中几乎不见使用 |

## 工程实践

实现时先读旧的更新平方统计，再写本步更新平方；用二维固定梯度序列逐步对照算法 1，防止分子提前更新或参数错用上上一步。PyTorch 接口仍提供外层 `lr` 缩放，和论文公式的默认单位缩放不是矛盾。用作感知或策略网络的优化器对照时，应固定其余训练配置；这篇论文没有机器人任务或真机结果。

## 关联页面

- [Adagrad](./adagrad.md)
- [RMSProp](./rmsprop.md)
- [Adam](./adam.md)
- [SGD](./sgd.md)
- [Deep Learning Optimizers 对比](../comparisons/deep-learning-optimizers.md)

## 参考来源

- [Zeiler 原论文 v1：算法与实验核对](../../sources/papers/adadelta-arxiv-1212-5701v1.md)

- [Deep Learning Optimizers 论文摘录](../../sources/papers/deep_learning_optimizers.md) — Zeiler (2012)
- [Understanding Deep Learning (Prince, 2023)](../../sources/books/udl_book.md)

## 推荐继续阅读

- [Zeiler, ADADELTA: An Adaptive Learning Rate Method (arXiv:1212.5701)](https://arxiv.org/abs/1212.5701)
- [PyTorch torch.optim.Adadelta](https://pytorch.org/docs/stable/generated/torch.optim.Adadelta.html)
