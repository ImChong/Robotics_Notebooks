# MiniMax Sparse Attention 2: Hardware-Efficient Long-Context Modeling at Frontier Scale

- **原文：** [arXiv:2612.07395v1](https://arxiv.org/abs/2612.07395v1) · [PDF](https://arxiv.org/pdf/2612.07395v1)
- **通读：** 已完成
- **范围：** arXiv v1；核对架构、评测与适用边界，重点是§2–4、图 13 与 §5 评测。
- **研究团队：** MiniMax。
- **发布核查：** [作者发布快照](https://github.com/MiniMax-AI/MiniMax-M4/tree/d9eb072eccf724f68ad96c53d0a57cd887d4843c)。该快照未提供可运行的论文实现。

## 核对记录

- 方法：主分支用共享的键值表征提高矩阵单元利用率；索引分支用低精度多头分数和最大值归约选块，并用学习到的池化压缩索引键。两层提前计算用于重叠打分与 KV 加载。
- 实验：作者报 M4 相较 M3 每 token、每层的 KV 缓存为四分之一；相对 MSA，FP8 的稀疏注意力核吞吐在 prefill/解码分别为 4.48×/8.00×。
- 口径：算子 TFLOP/s 并非端到端 token/s。查看 M4 发布仓时应把技术文档、线上模型与可运行 MSA2 内核分开。
