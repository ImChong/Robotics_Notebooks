# Mind the Phase（arXiv:2609.06958）

- **核对范围：** [arXiv 2609.06958v2 PDF](https://arxiv.org/pdf/2609.06958v2)，共 26 页；核对正文 §1–6、相关图及附录的支持相位定义、样本和谱指标。
- **通读：** 已完成

> 来源归档（ingest）

- **标题：** 关注步态相位：腿式运动策略的有效秩与表征健康度
- **英文标题：** Mind the Phase: Effective Rank and Representation Health in Legged Locomotion
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2609.06958>
- **PDF：** <https://arxiv.org/pdf/2609.06958>
- **开源：** 截至入库日 **未见** 官方仓库（步骤 2.5：项目页/arXiv 未给出可运行代码链接）。
- **入库日期：** 2026-09-14
- **策展索引：** [wechat_shenlan_weekly_humanoid_quadruped_2026-09-14.md](../blogs/wechat_shenlan_weekly_humanoid_quadruped_2026-09-14.md)

## 核心论文摘录

### 1) 分相位有效秩

- Jacobian effective rank 随步态相位变化。
- **对 wiki 的映射：** [../../wiki/entities/paper-mind-the-phase-effective-rank-legged-locomotion.md](../../wiki/entities/paper-mind-the-phase-effective-rank-legged-locomotion.md)

### 2) 全局平均掩盖差异

- 应按相位诊断表征坍缩。
- **对 wiki 的映射：** [../../wiki/entities/paper-mind-the-phase-effective-rank-legged-locomotion.md](../../wiki/entities/paper-mind-the-phase-effective-rank-legged-locomotion.md)

### 3) 网络改动降抖动

- Spot 关节抖动约降 3 倍。
- **对 wiki 的映射：** [../../wiki/entities/paper-mind-the-phase-effective-rank-legged-locomotion.md](../../wiki/entities/paper-mind-the-phase-effective-rank-legged-locomotion.md)

## 步骤 2.5 开源核查

- 已检索 arXiv 摘要与常见项目页关键词（GitHub/code）；**未发现**可运行官方实现。
- 若后续发布代码，应同步 `sources/repos/` 与本 wiki 页「工程实践」与「源码运行时序图」。

## 当前提炼状态

- [x] 公众号周更 ingest 映射
- [x] wiki 实体页

## 复核补记 · 2026-12-12

- 特征秩与策略雅可比秩不可混用。按摆腿主导/支撑主导分组后能看见全局秩隐藏的差异；SimBa 早期特征秩平均上升约 25%，图中步态奖励只约升 4%。
- 定期从 checkpoint 采集观测及足接触再分相位算有效秩。原文用平地盲走设计隔离现象，未对 RNN、Transformer 及特权师生框架做同样覆盖。
- 对 wiki 的映射：[正文](../../wiki/entities/paper-mind-the-phase-effective-rank-legged-locomotion.md)。
