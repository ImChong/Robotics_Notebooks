# Continuous Control with Deep Reinforcement Learning

- **类型：** paper
- **原文：** [论文 PDF](https://arxiv.org/pdf/1509.02971) · [arXiv 摘要](https://arxiv.org/abs/1509.02971)
- **核对范围：** arXiv v6 全文 14 页，正文 §§1–6 和补充 §§7–9；对照 Algorithm 1、表 1/2、目标网络、像素输入和实验设定。
- **通读：** 已完成
- **版本指纹：** SHA-256 `34ef677ecdee8c2a72721c70c7d849191be72af39ac8691a12e8c2979a28feda`。

## 核心摘录（归纳）

1. 方法：Actor 直接输出连续动作，Critic 提供梯度；借助回放、噪声探索与慢变目标网络做 off-policy 训练。
2. 指标与条件：原论文连续控制环境的结果不是抓取真机证据；比较时固定探索噪声和评估是否加噪。
3. 使用边界：对 Q 过估、超参与探索噪声敏感；TD3 在同一家族进一步约束目标。

对 wiki 的映射：[DDPG：连续动作的确定性 Actor–Critic](../../wiki/entities/paper-ddpg.md)。

## 全文复核

表 1 报五次运行的平均与最好两列，评估不加探索噪声。MuJoCo 回报按随机为 0、iLQG 为 1 归一；TORCS 用原始量。像素设置叠三帧 RGB，而非单帧。
