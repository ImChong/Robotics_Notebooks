# Affine-Scaled Attention: Towards Flexible and Stable Transformer Attention

- **原文：** [arXiv:2602.23057v1](https://arxiv.org/abs/2602.23057v1) · [PDF](https://arxiv.org/pdf/2602.23057v1)
- **通读：** 已完成
- **范围：** arXiv v1；核对架构、评测与适用边界，重点是§3 的权重仿射变换、§5 表 1–2 与 §8 局限。
- **研究团队：** NAVER Cloud。
- **发布核查：** 未核实本工作专属可运行实现。

## 核对记录

- 方法：标准 softmax 让每个头分配固定总量。作者在归一化权重上加入输入相关的尺度和偏置，分开控制分配形状和聚合强度。
- 实验：表 1 对比 0.5B、1B、3B，统一使用 20B FineWebEdu token 和 2,048 序列长度；3B Affine-Scaled 的常识评测平均为 62.4%。
- 口径：判断是否适用要分别看梯度波动、语言建模和下游准确率；未见长上下文或机器人闭环验证。
