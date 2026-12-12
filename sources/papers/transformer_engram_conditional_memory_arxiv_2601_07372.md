# Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models

- **原文：** [arXiv:2601.07372v1](https://arxiv.org/abs/2601.07372v1) · [PDF](https://arxiv.org/pdf/2601.07372v1)
- **通读：** 已完成
- **范围：** arXiv v1；核对架构、评测与适用边界，重点是§2 查表与门控、§3 稀疏容量分配、§5 长上下文。
- **研究团队：** DeepSeek-AI、北京大学。
- **发布核查：** [作者发布快照](https://github.com/deepseek-ai/Engram/tree/fb7f84a21f91223715394a33a1dc24bbfb7f788e)。

## 核对记录

- 方法：将局部 token 组合映射到确定性哈希表，读取 n-gram 向量后经当前上下文门控和短卷积注入主干。把一部分容量从专家计算分到可稀疏读取的表里。
- 实验：长上下文评测的对齐预训练损失设置下，Engram-27B Multi-Query NIAH 为 97.0，MoE-27B 为 84.2；这是一项检索分数。
- 口径：哈希查表的寻址复杂度不等于端到端零开销。公开例程含占位注意力和 MoE，不能复现实验主干。
