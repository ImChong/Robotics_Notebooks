# Continuous Control with Deep Reinforcement Learning

- **类型：** paper
- **原文：** [论文 PDF](https://arxiv.org/pdf/1509.02971) · [arXiv 摘要](https://arxiv.org/abs/1509.02971)
- **核对范围：** 下载并核对作者 PDF（14 页，v6）标题、方法与本文引用的评测口径；尚未完成逐节、全部实验与附录复读。
- **通读：** 未完成
- **版本指纹：** SHA-256 `34ef677ecdee8c2a72721c70c7d849191be72af39ac8691a12e8c2979a28feda`。

## 核心摘录（归纳）

1. 方法：Actor 直接输出连续动作，Critic 提供梯度；借助回放、噪声探索与慢变目标网络做 off-policy 训练。
2. 指标与条件：原论文连续控制环境的结果不是抓取真机证据；比较时固定探索噪声和评估是否加噪。
3. 使用边界：对 Q 过估、超参与探索噪声敏感；TD3 在同一家族进一步约束目标。

对 wiki 的映射：[DDPG：连续动作的确定性 Actor–Critic](../../wiki/entities/paper-ddpg.md)。
