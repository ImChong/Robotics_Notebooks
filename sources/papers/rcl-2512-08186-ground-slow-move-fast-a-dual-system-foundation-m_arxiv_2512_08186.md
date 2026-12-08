# Ground Slow, Move Fast

- **类型：** 论文原文
- **arXiv 与版本：** <https://arxiv.org/abs/2512.08186v1>
- **PDF：** <https://arxiv.org/pdf/2512.08186v1>

- **通读：** 已完成
- **核对范围：** 通读 arXiv:2512.08186v1 正文第 1–7 节、表 1–4、图 1–11 与附录 A–B

## 原文核对

- 表 3 的 R2R 未见场景成功率从标准任务 64.3% 降到 Social-VLN 的 37.2%，动态行人碰撞率为 35.4%。附录 A 的第二阶段冻结 QwenVL，仅训练四个轨迹查询及扩散策略，生成 32 个定间隔轨迹点。
- DualVLN 的慢系统按语言和视觉定位中期像素目标，快扩散策略由显式目标和隐式条件共同指导短期局部轨迹。Social-VLN 另测有动态人的环境。
- 对应条目：[Ground Slow, Move Fast](../../wiki/entities/paper-rcl-2512-08186-ground-slow-move-fast-a-dual-system-foundation-m.md)
- 源码运行入口：[internrobotics-internnav](../repos/internrobotics-internnav.md)。
