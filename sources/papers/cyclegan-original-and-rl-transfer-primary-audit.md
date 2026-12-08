# CycleGAN 与 RL-CycleGAN 一手对照

- **类型：** 论文原文
- **原文：** <https://arxiv.org/html/1703.10593v7>
- **通读：** 已完成
- **核对范围：** Zhu 等 ICCV 2017 原论文正文、双向目标与失败案例，以及 Rao 等 CVPR 2020 / arXiv:2006.09001v1 正文 §§1–7、表 1–4、附录 A–B。

## 原文核对

CycleGAN 从不配对的域样本学习两个方向生成器和判别器，用双向循环重建约束映射；循环可逆不等于保留任务几何。RL-CycleGAN 在两套视觉机器人抓取任务中评估迁移，以相同动作约束转换与循环还原前后同域 Q 值。其附录将 TD 损失只用于更新 Q，场景一致性只用于更新生成器，而非把原始 CycleGAN 当作动力学迁移。第二原文：https://arxiv.org/pdf/2006.09001v1。

对应[知识页](../../wiki/methods/cyclegan-sim2real.md)。
