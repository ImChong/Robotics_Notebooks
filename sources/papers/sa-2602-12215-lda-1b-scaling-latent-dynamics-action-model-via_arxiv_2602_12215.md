# LDA-1B

- **类型：** 论文原文
- **PDF：** <https://arxiv.org/pdf/2602.12215v2>

- **通读：** 已完成

- **核对范围：** 通读第 I–VI 节、表 I–IV 与附录 A–E，含 24 项仿真明细、真机评分细则与 EI-30k 数据对齐

## 原文核对

- 冻结 DINOv3，视觉目标 3 Hz、动作 10 Hz。高质轨迹训练四个目标，低质轨迹用于动力学和视觉预测，无动作视频只监督视觉预测。RoboCasa-GR1 平均 55.4%，同源 GR00T-EI10k 为 51.3%。真机表 IV 的两个任务混入低质轨迹后各提升 10 个百分点。
- 对应条目：[LDA-1B](../../wiki/entities/paper-sa-2602-12215-lda-1b-scaling-latent-dynamics-action-model-via.md)
