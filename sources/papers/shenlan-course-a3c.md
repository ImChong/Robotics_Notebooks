# Asynchronous Methods for Deep Reinforcement Learning

- **类型：** paper
- **原文：** [论文 PDF](https://arxiv.org/pdf/1602.01783) · [arXiv 摘要](https://arxiv.org/abs/1602.01783)
- **核对范围：** arXiv v2 全文，§§1–6、补充 §§7–9、Algorithm S2–S3、Fig S5–S11 和 Table S3。
- **通读：** 已完成
- **版本指纹：** SHA-256 `f56a70559364254c4d60d9b697e7345add402ae1de081075aaddc060c5cbe964`。

## 核心摘录（归纳）

1. 方法：不同 worker 采样降低相关性，不需要经验回放；A3C 以策略梯度和价值基线共同学习。
2. 指标与条件：论文包括 Atari、连续控制及 3D 游戏等，比较墙钟训练效率时要核对线程与硬件。
3. 使用边界：异步梯度可能滞后；与同步 A2C 的批更新节奏不同。

对 wiki 的映射：[A3C：异步优势 Actor–Critic](../../wiki/entities/paper-a3c.md)。

## 全文复核

标准 n 步异步实现对非终止状态用 V 自举并提交共享梯度；MuJoCo 连续控制实验用整回合回报、不做该自举，且为 CPU 仿真。Atari 分数为归一回报，不是成功率。
