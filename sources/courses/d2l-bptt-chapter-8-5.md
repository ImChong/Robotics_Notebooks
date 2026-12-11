# Dive into Deep Learning §8.5: Backpropagation Through Time

> 来源归档（ingest）

- **来源：** <https://d2l.ai/chapter_recurrent-neural-networks/bptt.html>
- **入库日期：** 2026-12-12
- **通读：** 已完成
- **核对范围：** 通读作者公开教材 §8.5（.1 Jacobian 递推与示例、.2 分窗、.3 总结、.4 练习）；不是 Werbos 历史论文原文或具身 RL 实验。

## 核对笔记

- 共享权重的梯度是所有展开位置贡献的总和；某隐状态的梯度同时接收当前输出和下一状态返回的贡献。
- 教材的 tanh RNN 例子测量末端损失梯度在不同时滞的衰减；这不是所有 RNN 或模型式 RL 的固定有效视野。裁剪保护更新尺度，并不会恢复衰减的长程相对信号。
- 截断可跨窗继续传隐状态的数值，但断开梯度；将历史数值带到下段不等于对前段损失归因。

## 对 wiki 的映射

- [bptt](../../wiki/concepts/bptt.md)
