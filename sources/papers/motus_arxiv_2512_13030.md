# Motus: A Unified Latent Action World Model

- **出处：** arXiv:2512.13030v2，2025-12-25
- **原文：** <https://arxiv.org/abs/2512.13030v2>
- **项目页：** <https://motus-robotics.github.io/motus>
- **代码：** <https://github.com/thu-ml/Motus>，见[源码归档](../repos/thu-ml-motus.md)
- **核对范围：** 2026-12-07，v2 正文 §1–6，附录的模式条件、扩展评测、实现细节与数据配置。核对表 1–3、6–7、11–14 与 §4 的三阶段训练和光流潜动作。项目页链接了官方训练和推理仓。
- **通读：** 已完成

## 原文要点

- 理解专家、视频生成专家与动作专家共享注意力交互。训练分别对视频潜变量和动作施加 rectified flow 目标，推理按模式固定或生成不同模态。
- 无动作标注的视频用光流构造低维潜动作。第一阶段适配视频生成骨干，第二阶段用潜动作统一训练，第三阶段以目标机器人的真实动作做监督微调。
- RoboTwin 2.0 表 2 报告 Motus clean/randomized 平均成功率 88.66%/87.02%。论文的实机表使用按子目标加权的 partial success，和仿真完整任务成功率口径不同。

## 对 wiki 的映射

- [Motus](../../wiki/entities/paper-sa-2512-13030-motus-a-unified-latent-action-world-model.md)
