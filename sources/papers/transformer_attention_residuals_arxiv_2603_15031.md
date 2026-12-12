# Attention Residuals

- **原文：** [arXiv:2603.15031v1](https://arxiv.org/abs/2603.15031v1) · [PDF](https://arxiv.org/pdf/2603.15031v1)
- **通读：** 已完成
- **范围：** arXiv v1；核对架构、评测与适用边界，重点是原文方法段、Block AttnRes 的流水线及两阶段计算、48B 实验。
- **研究团队：** Moonshot AI / Kimi。
- **发布核查：** [作者发布快照](https://github.com/MoonshotAI/Attention-Residuals/tree/85e22310fe5ee860b4a023de312d791de8a5a5e6)。该快照未提供可运行的论文实现。

## 核对记录

- 方法：用深度方向的 softmax 聚合替代等权残差累加。Full AttnRes 读取全部前层结果，Block AttnRes 聚合已完成块的表示和当前块的部分结果，以降低通信与内存管理开销。
- 实验：报告将该模块集成到 48B 总参数、3B 激活参数的 Kimi Linear 上，预训练 1.4T token，并另做缩放与消融。
- 口径：新增深度表示的访问和流水线通信成本；没有对应训练仓或公开模型快照可核对本组数字。
