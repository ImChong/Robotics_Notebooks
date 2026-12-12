# LoopMap: Structure-from-Motion by Looping a Feedforward Transformer

- **类型：** paper
- **版本：** arXiv:2612.10865v1，2026-12-07
- **原文：** [摘要](https://arxiv.org/abs/2612.10865v1) · [PDF](https://arxiv.org/pdf/2612.10865v1)
- **作者：** Linfei Pan、Samuel Rota Bulò、Nikhil Keetha、Duncan Zauss、Yuchen Zhang、Manuel Lopez-Antequera、Peter Hedman、Peter Kontschieder、Johannes Schönberger
- **机构：** Meta Reality Labs、卡内基梅隆大学
- **项目与发布：** [官方项目页归档](../sites/loopmap.md) · [固定源码和权重归档](../repos/loopmap.md)
- **核对范围：** v1 正文 §§1–6、图 2/3、表 1–6；附录训练、停止规则、基准口径、重建范式和长序列显存结果。
- **通读：** 已完成

1. §3 / 图 2：保留一次编码的图像表征，每轮把它与上一轮隐状态合并并重跑共享聚合器；训练按随机次数展开，只对最后一轮反传。[核心原理](../../wiki/entities/paper-loopmap.md#核心原理)
2. §4 / 表 1：TDX 23 个数据集聚合，2–128 视图下自适应版的相对位姿 AUC@5° 为 78.3；固定一轮为 69.0，全分辨率 COLMAP 为 58.2。最长序列档按独立协议评估，不应当成 TDX 同一数据分布。[实验与评测](../../wiki/entities/paper-loopmap.md#实验与评测)
3. §5 / §6 / 表 23：可见性图更稀疏时通常需要更多轮；受控实验的一跳现象不是 Transformer 普遍定理。模型整体处理成组图像、几何尺度不定，现有 SLAM 评估为离线。[局限与风险](../../wiki/entities/paper-loopmap.md#局限与风险)
