# SwiftWAM: Rolling Multi-Horizon Latent World-Action Models from Scratch for Real-Time Manipulation

- **原文：** [作者发布](https://arxiv.org/abs/2612.29342v1) · [PDF](https://arxiv.org/pdf/2612.29342v1)。
- **核对范围：** arXiv v1。23 页，正文 §1–6、附录 A–C、图 1–8 和表 1–10，并查看主要图表的页面渲染。
- **通读：** 已完成
- **复现边界：** 从零训练指世界动作建模模块，视觉特征提取器冻结而非从零训练；仿真成绩、推理耗时和真机端到端周期应分开比较。 未运行外部代码或模型。
- [固定版本的源码入口](https://github.com/DAGroup-PKU/SwiftWAM/blob/290380e70a74072f8ff342f30addea7c7047852e/swiftwam/policy.py)（静态核对，未执行）

- **正文核对补记：** §4.5 在 COBOT MAGIC 与 24 GB RTX 4090 上报告 TensorRT FP8 优化后的原生策略 30 Hz，120 Hz 是线性插值；请求 p50 7.5 ms、p95 8.7 ms，不等于整机周期。真机四类条件合计 69 次，传送带 9/15、静态递送 14/15、移动手递送 20/32、清理 6/7；试验用不同推理配置，不全是 30 Hz。异步版本用上一周期平移一帧的计划配当前腕部和本体观测，当前世界模型更新在动作发出后进行。
