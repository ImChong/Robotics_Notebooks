# RoboDreamer（arXiv:2609.07096）

- **核对范围：** [arXiv 2609.07096v2 PDF](https://arxiv.org/pdf/2609.07096v2)，共 23 页；核对正文 §1–5、表 1–5 与附录的策略输入、权重和部署。
- **通读：** 已完成

> 来源归档（ingest）

- **标题：** RoboDreamer：基于预测状态空间模型的前瞻式人形运动控制
- **英文标题：** RoboDreamer: Anticipatory Humanoid Locomotion with Predictive State-Space Models
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2609.07096>
- **PDF：** <https://arxiv.org/pdf/2609.07096>
- **开源：** 截至入库日 **未见** 官方仓库（步骤 2.5：项目页/arXiv 未给出可运行代码链接）。
- **入库日期：** 2026-09-14
- **策展索引：** [wechat_shenlan_weekly_humanoid_quadruped_2026-09-14.md](../blogs/wechat_shenlan_weekly_humanoid_quadruped_2026-09-14.md)

## 核心论文摘录

### 1) 两阶段 Teacher-Student

- 先训预测状态空间模型，再蒸馏可部署策略。
- **对 wiki 的映射：** [../../wiki/entities/paper-robodreamer-anticipatory-humanoid-locomotion.md](../../wiki/entities/paper-robodreamer-anticipatory-humanoid-locomotion.md)

### 2) 随机掩码 + 下一观测一致性

- 强迫模型补全缺失感知，提升前瞻质量。
- **对 wiki 的映射：** [../../wiki/entities/paper-robodreamer-anticipatory-humanoid-locomotion.md](../../wiki/entities/paper-robodreamer-anticipatory-humanoid-locomotion.md)

### 3) Mamba 长序列 + 推理动作细化

- 长时依赖与在线 action refinement。
- **对 wiki 的映射：** [../../wiki/entities/paper-robodreamer-anticipatory-humanoid-locomotion.md](../../wiki/entities/paper-robodreamer-anticipatory-humanoid-locomotion.md)

## 步骤 2.5 开源核查

- 已检索 arXiv 摘要与常见项目页关键词（GitHub/code）；**未发现**可运行官方实现。
- 若后续发布代码，应同步 `sources/repos/` 与本 wiki 页「工程实践」与「源码运行时序图」。

## 当前提炼状态

- [x] 公众号周更 ingest 映射
- [x] wiki 实体页

## 复核补记 · 2026-12-12

- 表 1 的 FineDance/LAFAN1 是 IsaacLab 和 MuJoCo 动作误差，均不是真机通过率。G1 实机没有系统注入感知扰动，不能把模拟丢帧对照当作真实故障验证。
- 先区分遮蔽训练/蒸馏与 Mamba 骨干的增益。部署可用同一遮蔽接口推断缺失历史及动作块，不等于所有动作必须开环执行或所有状态都能补回。
- 对 wiki 的映射：[正文](../../wiki/entities/paper-robodreamer-anticipatory-humanoid-locomotion.md)。
