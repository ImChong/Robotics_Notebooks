# CounterStrike-25K: A Large, Multi-View Gameplay Dataset for Multi-Agent Imitation Learning & Shared World Modeling

- **作者：** Anirudhh Ramesh（在 ETH Zürich 就读期间完成）。
- **原文：** [arXiv v1](https://arxiv.org/abs/2612.01376v1) · [PDF](https://arxiv.org/pdf/2612.01376v1)
- **核对范围：** arXiv v1 共 27 页，正文 §§1–6 和附录 A–F，含小时数定义、质量检查、实验设计、存储与标签、发布层级及示例。
- **通读：** 已完成

1. 论文约 25,000 为 POV-hours，另报告不同同时视角数下的重叠时长；最终线上 25K manifest 与 PDF 初期近似统计口径分开处理。
2. 附录 E.1 明示 10K 是单地图；正文 §3.2 深度仅见小版本，10K/25K 没有 3D 骨骼。
3. §4 录制动作与重排动作的 EPE 对照用于检查敏感性；三种子配对结果没有建立可靠的同步训练收益。

对 wiki 的映射：[CounterStrike-10K](../../wiki/entities/dataset-counterstrike-10k.md)。
