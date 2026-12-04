# Playing Atari with Deep Reinforcement Learning

- **类型：** paper（NIPS Deep Learning Workshop 2013）
- **作者：** Volodymyr Mnih、Koray Kavukcuoglu、David Silver、Alex Graves、Ioannis Antonoglou、Daan Wierstra、Martin Riedmiller
- **机构：** DeepMind Technologies。
- **版本：** arXiv:1312.5602v1，2013-12-19；[DOI](https://doi.org/10.48550/arXiv.1312.5602)。
- **原文：** [版本页](https://arxiv.org/abs/1312.5602v1) · [全文 HTML](https://arxiv.org/html/1312.5602v1) · [PDF](https://arxiv.org/pdf/1312.5602v1)。
- **核对范围：** 2026-12-04 核对 v1 正文 §1–6、算法 1、图 2–3、表 1 与相关参考文献。
- **通读：** 已完成
- **复现状态：** 未确认与这一版匹配的作者可运行源码；公开 DQN 3.0 仓库明确对应 2015 Nature 论文。

## 核心摘录与映射

1. §2 与 §4：离线策略目标与行为分布不同；随机抽取回放批次，在线 Q 网络生成每个合法动作的估值。对 wiki 的映射：[训练闭环](../../wiki/entities/paper-playing-atari-deep-reinforcement-learning.md#核心原理)。
2. 算法 1 与 §4.1：算法的非终止 TD 目标使用当前网络，不是 2015 年每隔固定步数同步的独立目标网络；输入是裁剪后的四帧。对 wiki 的映射：[流程总览](../../wiki/entities/paper-playing-atari-deep-reinforcement-learning.md#流程总览)。
3. §5.3、表 1：平均成绩和单局最佳成绩分开；三项超过作者的人类参照，Space Invaders 未超过最佳 HNeat。对 wiki 的映射：[评测与对比](../../wiki/entities/paper-playing-atari-deep-reinforcement-learning.md#评测与对比)。
