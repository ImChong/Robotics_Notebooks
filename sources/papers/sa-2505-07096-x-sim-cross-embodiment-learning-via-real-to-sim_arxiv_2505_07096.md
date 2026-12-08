# X-Sim

- **类型：** 论文原文
- **arXiv 与版本：** <https://arxiv.org/abs/2505.07096v5>
- **PDF：** <https://arxiv.org/pdf/2505.07096v5>

- **通读：** 已完成
- **核对范围：** 通读 arXiv:2505.07096v5 正文 §§1–6、图 1–9 与附录 §8 的奖励、扫描、训练及消融。

## 原文核对

- 作者只保留成功合成轨迹用于扩散策略训练，用 10 条真实 rollout 对齐图像表示。主要跨任务指标是分阶段进度，Mustard Place 的 1 分钟与 10 分钟对照才单独汇报成功率。
- X-Sim 从人类 RGB-D 视频重建场景，通过物体运动定义奖励，在仿真训练后蒸馏成图像条件扩散策略。实机使用配准过的图像分布。
- 对应条目：[X-Sim](../../wiki/entities/paper-sa-2505-07096-x-sim-cross-embodiment-learning-via-real-to-sim.md)
- 官方项目页核查：[sa-2505-07096-x-sim-cross-embodiment-learning-via-real-to-sim-project](../sites/sa-2505-07096-x-sim-cross-embodiment-learning-via-real-to-sim-project.md)。
- 源码运行入口：[portal-cornell-x-sim](../repos/portal-cornell-x-sim.md)。
