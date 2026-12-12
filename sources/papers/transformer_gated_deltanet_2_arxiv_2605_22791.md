# Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention

- **原文：** [arXiv:2605.22791v1](https://arxiv.org/abs/2605.22791v1) · [PDF](https://arxiv.org/pdf/2605.22791v1)
- **通读：** 已完成
- **范围：** arXiv v1；核对架构、评测与适用边界，重点是§3 更新式、§4 表 2–3。
- **研究团队：** NVIDIA 等。
- **发布核查：** [作者发布快照](https://github.com/NVlabs/GatedDeltaNet-2/tree/de8476de0fecae08fc16f0bf3154900244c61c73)。

## 核对记录

- 方法：用固定大小的递推状态积累记忆；在保留逐通道衰减的同时，用独立的 key 轴擦除门和 value 轴写入门，避免同一标量控制两种更新。
- 实验：表 2 的 1.3B 纯递推模型，以 100B FineWeb-Edu token 训练，综合准确率 53.11%；混合模型 53.97% 是另一组。表 3 分开报告单针、多键和长度。
- 口径：固定状态显存仅指递推部分；混合模型仍可使用注意力缓存。检索分数不能替代应用延迟测量。
