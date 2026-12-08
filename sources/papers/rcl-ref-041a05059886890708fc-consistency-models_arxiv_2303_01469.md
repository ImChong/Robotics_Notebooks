# Consistency Models

- **类型：** 论文原文
- **arXiv 与版本：** <https://arxiv.org/abs/2303.01469v2>
- **PDF：** <https://arxiv.org/pdf/2303.01469v2>

- **通读：** 已完成
- **核对范围：** 通读 arXiv:2303.01469v2 正文第 1–7 节、算法 1–4、表 1–3 与附录 A–E

## 原文核对

- CIFAR-10 一步/两步一致性蒸馏 FID 为 3.55/2.93，独立一致性训练表 1 为 8.70/5.83。附录 B.3 的连续时间一致性训练对比为稳定训练而从预训练 EDM 初始化，正文的离散训练可随机初始化。
- 一致性函数让同一概率流轨迹上的点映射到共同端点。作者分别研究蒸馏和从数据训练，并通过一步、多步的样本质量比较速度收益。
- 对应条目：[Consistency Models](../../wiki/entities/paper-rcl-ref-041a05059886890708fc-consistency-models.md)
- 源码运行入口：[openai-consistency-models](../repos/openai-consistency-models.md)。
