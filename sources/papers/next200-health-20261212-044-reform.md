# ReFORM：Support 约束的 Reflected Flow Offline RL：一手资料核对

- **类型：** paper
- **固定原文或官方入口：** <https://arxiv.org/pdf/2602.05051v1>；[ICLR 2026 会议条目](https://openreview.net/forum?id=YvFsyRReeN)
- **核对范围：** v1 已接收会议稿 §4–6、Fig. 2–5、附录理论与复现参数。
- **通读：** 已完成

三步为拟合 BC flow、用反射流学习有界输入上的噪声操纵、蒸馏。Fig. 2 的 40 个 OGBench 任务用 CLEAN 和 NOISY 离线数据，每任务三个种子／训练后每模型 32 个初态，分数按该任务参评算法的回报范围归一化。约束只保证在拟合的 BC 支撑内，继承 BC 自身的分布外误差；不是部署安全保证。
