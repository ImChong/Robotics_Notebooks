# LiteVA: A Compact Task-Conditioned Vision-Action Policy for Real-Time Industrial Manipulation

- **类型：** paper
- **机构：** 杰克科技、Aitu 具身智能、北京大学、纽约大学
- **原文：** [arXiv 2612.07734v1](https://arxiv.org/abs/2612.07734v1) · [HTML](https://arxiv.org/html/2612.07734v1) · [PDF](https://arxiv.org/pdf/2612.07734v1)
- **代码：** https://github.com/aitu-tech/LiteVA
- **核对范围：** 2612.07734v1，16 页；方法、实验、局限与随文附录，重点见下列对应页。
- **通读：** 已完成

## 核心摘录

1. §4 的 ConvNeXt V2 Atto 负责编码视觉，策略将任务 ID、状态和视觉合成条件；从本体条件的可学习源分布开始生成动作块。任务 ID 由工位调度给定，模型不负责开放语言落地。 对 wiki 的映射：[详情](../../wiki/entities/paper-liteva.md#核心原理)。
2. §5–6：固定 500 案例的 RoboTwin 2.0 上作者报 78.5%，同设定 SmolVLA 30.3%；Franka FR3 四项任务总计 67/100 对 50/100。954 万参数模型在 Jetson AGX Orin 上 14.2 ms 对应 TensorRT 的仿真任务检查点和 50 步动作块，不是实机端到端完成时间。 对 wiki 的映射：[详情](../../wiki/entities/paper-liteva.md#评测)。
3. 作者已公开可追溯入口。本次仅静态核对源码，未训练、跑仿真或部署真机。 对 wiki 的映射：[详情](../../wiki/entities/paper-liteva.md#工程实践)。
