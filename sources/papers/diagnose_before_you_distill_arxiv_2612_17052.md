# Diagnose Before You Distill: Few-Step World-Action Models Without Training

- **原文：** [arXiv v1](https://arxiv.org/abs/2612.17052v1) · [PDF](https://arxiv.org/pdf/2612.17052v1) · [HTML](https://arxiv.org/html/2612.17052v1)
- **通读：** 已完成
- **范围：** arXiv v1 正文与相关实验附录，重点核对表 3、视频条件错配分析与附录 H。
- **作者/维护方：** Zihan Su（哈佛大学）。

## 核对记录

- 方法：在 LingBot-VA 和 Fast-WAM 的少步推理中定位视频到动作的不同噪声条件、单步过强的无分类器引导和纯噪声端点速度误标，再在推理时修正。
- 实验或发布证据：四种 WAM 在 RoboTwin 2.0 每个去噪器用两步，平均任务成功率最多下降 2.9 个百分点；单步的随机场景修正后，LingBot-VA 达 88.6%，相对发布配置的推理约快 10.3 倍。
- 边界：速度是推理对照，不是传感器到执行器的端到端时延。论文引用的公开 WAM 代码不能当作本篇修正方法的独立实现。
