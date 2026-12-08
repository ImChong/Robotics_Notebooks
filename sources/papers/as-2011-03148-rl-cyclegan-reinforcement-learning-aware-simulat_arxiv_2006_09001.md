# Rl-cyclegan

- **类型：** 论文原文
- **arXiv 与版本：** <https://arxiv.org/abs/2006.09001v1>
- **PDF：** <https://arxiv.org/pdf/2006.09001v1>

- **通读：** 已完成
- **核对范围：** 通读 arXiv:2006.09001v1 正文 §§1–7、表 1–4，以及附录 A–B 的训练与仿真物体设置。

## 原文核对

- 附录 A 将 TD 损失梯度仅用于 Q，将 RL 场景一致性仅用于生成器。两者都做完整反传再选更新对象，以降低生成器隐藏 Q 值的风险。5,000 条真实离策略 episode 同时用于域适应与抓取学习。
- RL-CycleGAN 为转换前后图像约束 Q 值一致，补足只依靠外观与循环重构的像素迁移。论文在两套抓取机器人上测量混合数据与实体微调。
- 对应条目：[Rl-cyclegan](../../wiki/entities/paper-as-2011-03148-rl-cyclegan-reinforcement-learning-aware-simulat.md)
