# DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence

- **原文：** [arXiv:2606.19348v1](https://arxiv.org/abs/2606.19348v1) · [PDF](https://arxiv.org/pdf/2606.19348v1)
- **通读：** 已完成
- **范围：** arXiv v1；核对架构、评测与适用边界，重点是§2.3 混合注意力、图 1、表 1 与 §6。
- **研究团队：** DeepSeek-AI。
- **发布核查：** [作者发布快照](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/tree/b5968e9190ef611bbf34a7229255be88a0e937c1/inference)。

## 核对记录

- 方法：把局部窗口与压缩的全局历史结合。CSA 压缩后仍对历史块做内容选择，HCA 则以更高压缩率聚合历史，不再用相同的 Top-k 机制。
- 实验：表 1 的 V4-Flash 与 V4-Pro 分别为 284B/13B 与 1.6T/49B（总量/激活量）；图 1 分别给出上下文长度下的 KV 缓存和理论推理 FLOPs。
- 口径：近百万 token 的模型配置不等于长文本所有位置均能精确检索。官方推理示例不包含训练数据和生产服务。
