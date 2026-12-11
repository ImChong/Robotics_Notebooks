---
type: method
tags: [deep-learning, optimization, adagrad, adaptive, training]
status: complete
updated: 2026-12-12
summary: "Adagrad 按参数维度累积梯度平方并缩放步长；相对少更新的坐标有更大的缩放，累积不重置也可能使后期更新变慢。"
related:
  - ./rmsprop.md
  - ./adadelta.md
  - ./adam.md
  - ./sgd.md
  - ../comparisons/deep-learning-optimizers.md
original:
  - ../../sources/repos/pytorch-291-adagrad-implementation.md
sources:
  - ../../sources/repos/pytorch-291-adagrad-implementation.md
  - ../../sources/papers/deep_learning_optimizers.md
  - ../../sources/books/udl_book.md
---

# Adagrad（自适应梯度）

## 一句话定义

给每个参数维护梯度平方的历史和，用历史和的平方根缩放下一步梯度。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| Adagrad | Adaptive Gradient Algorithm | 随历史梯度调整预条件 |
| SGD | Stochastic Gradient Descent | 未做逐坐标缩放的基线 |
| LR | Learning Rate | 步长的全局基数 |
| EMA | Exponential Moving Average | Adagrad 没有指数遗忘项 |

## 为什么重要

只看全局学习率时，尺度差异很大的坐标都用相同的缩放。若某些参数长期接收较大的梯度，Adagrad 会更早减小其缩放；这使相对稀疏的特征不必跟着活跃坐标同幅缩小。稀疏梯度不同于稀疏奖励。

## 核心原理

用 \(g_t\) 表示当前梯度，\(S_t\) 表示各维累计量，\(\theta_t\) 表示更新前的参数。取 PyTorch 的无权重衰减、无学习率衰减单张量更新，\(\eta\) 是全局步长，\(\epsilon\) 是数值稳定项：

$$
S_t = S_{t-1} + g_t \odot g_t,\qquad
\theta_{t+1} = \theta_t - \eta\,g_t \oslash (\sqrt{S_t}+\epsilon).
$$

\(\odot\)、\(\oslash\) 分别是逐元素乘和除；平方根也逐元素计算。固定全局步长和非负初始累计量时，缩放只减不增，不表示实际的参数位移每步都变小。

```mermaid
flowchart LR
  G["当前梯度"] --> A["累积每维梯度平方"]
  A --> S["开方后加 epsilon"]
  G --> U["缩放当前梯度"]
  S --> U
  U --> P["更新参数，保留累计量"]
```

## 工程实践

先用两维梯度序列手算累计量和更新，再对照开关 `lr_decay`、`weight_decay` 和 `initial_accumulator_value` 后的结果。比较不同框架时写清根号内外的稳定项和恢复检查点时所保留的优化器状态。PyTorch 2.9.1 的单张量稀疏梯度支路会先合并重复索引，且不兼容非零 `weight_decay`。

### 源码运行时序图

以下仅对应固定 PyTorch 2.9.1 的稠密单张量分支，不是 fused 或 foreach 的实现时序。

```mermaid
sequenceDiagram
    participant T as 训练循环
    participant A as Adagrad.step
    participant F as adagrad 分派
    participant S as _single_tensor_adagrad
    T->>A: 已保存当前梯度
    A->>A: 汇集有梯度的参数和状态
    A->>F: 传入参数组和优化器选项
    F->>S: 选择单张量实现
    S->>S: 步计数加一并累加梯度平方
    S->>S: 开方加稳定项并更新参数
```

## 主要技术路线

- **对角预条件**：每维只保存自己的二阶累计量；上面的框架递推属于这一路径。
- **原论文的全矩阵与复合优化**：通过梯度外积建模坐标耦合，可带约束投影或近端正则，但不能把 PyTorch 对角更新当作全矩阵实现。
- **对比移动衰减变体**：[RMSProp](./rmsprop.md) 以指数滑动统计淡化过早的梯度，不保证在任何策略、数据或预算下都优于 Adagrad。

## 局限与风险

在长期高梯度或环境非平稳时，累计量没有遗忘机制，学习可能放慢。原文的遗憾界依赖在线凸优化假设，不外推为非凸网络收敛或机器人验收保证。训练比较应固定采样协议和批预算。

## 关联页面

- [深度学习基础](../concepts/deep-learning-foundations.md) · [SGD](./sgd.md) · [Adadelta](./adadelta.md) · [Adam](./adam.md)
- [优化器对比](../comparisons/deep-learning-optimizers.md)

## 参考来源

- [PyTorch Adagrad 原厂 API 与固定实现](../../sources/repos/pytorch-291-adagrad-implementation.md)
- [Duchi、Hazan、Singer 论文](https://jmlr.org/papers/v12/duchi11a.html)

## 推荐继续阅读

先用论文 §1.1 区分对角、全矩阵的含义，再按 PyTorch API 检查稳定项、累计量初值和稀疏输入的限制。
