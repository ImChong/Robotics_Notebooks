# LoopDrive: Compact End-to-End Autonomous Driving with Selectively Looped Transformers

- **类型：** 论文预印本
- **原文：** [arXiv v1](https://arxiv.org/abs/2612.06316v1) · [PDF](https://arxiv.org/pdf/2612.06316v1)
- **版本：** v1，2026-12-03
- **项目页：** https://victorvv-1024.github.io/LoopDrive/
- **代码：** https://github.com/AFARI-Research/LoopDrive
- **核对范围：** 正文 §§1–5、图 1–4 与表 1–5，附录评分权重、蒸馏、共享评分层消融、补充基准及不同循环预算与训练长度。
- **通读：** 已完成

| 位置 | 证据 | 对 wiki 的映射 |
|---|---|---|
| §3、图 2、蒸馏附录 | 感知与轨迹迭代共享、评分保持独立；区间条件和驾驶 LoRA | 核心机制 |
| §4.2、表 1–4 | NAVSIM-v1/v2 和 HUGSIM；效率为 FP32/batch 1/单 PPU 的模型前向 | 实验与评测 |
| §4.3、表 5、图 4、表 13 | 评分循环的负收益，蒸馏与 LoRA 分工，不同循环预算分数会饱和 | 结论与局限 |

[独立详情](../../wiki/entities/paper-loopdrive.md) · [源码归档](../repos/loopdrive.md)
