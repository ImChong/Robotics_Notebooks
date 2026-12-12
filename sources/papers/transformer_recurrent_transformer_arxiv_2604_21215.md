# The Recurrent Transformer: Greater Effective Depth and Efficient Decoding

- **原文：** [arXiv:2604.21215v1](https://arxiv.org/abs/2604.21215v1) · [PDF](https://arxiv.org/pdf/2604.21215v1)
- **通读：** 已完成
- **范围：** arXiv v1；核对架构、评测与适用边界，重点是§2 架构、分块算法、表 1–2。
- **研究团队：** Harvard / Kempner 等。
- **发布核查：** [作者发布快照](https://github.com/geniucos/recurrent-transformer/tree/a21b42d2bc292edb86ed1b62cee4bcab809a9d21)。

## 核对记录

- 方法：当前层查询本层先前 token 形成的 KV，而非只从前一层获得历史记忆。需处理新增的时间依赖，作者给出精确分块排程以减少高带宽内存流量。
- 实验：表 1 的 300M C4 预训练中，12 层循环模型验证交叉熵 2.867，对照 12 层 2.896；表 2 是长度 512 的单层前向延迟，不是服务跑分。
- 口径：用较少层可能减少 KV，但这不是常量缓存的线性注意力。端到端需分别量预填充、解码和峰值显存。
