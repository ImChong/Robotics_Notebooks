# GLoRI（arXiv:2609.05994）

- **通读：** 已完成
- **核对范围：** [arXiv 2609.05994v1](https://arxiv.org/html/2609.05994v1) §I–V，表 I–VII及参考文献；HTML 快照 SHA-256 `bdd60a635ab34255af329e680a198fd3784aec2b3b343cf81f66f96da00fdc64`。仅静态核对；未运行仿真、训练或真机。
- **原文口径：** 测试于留出的 HuMoTo 参考时，整段完成率为 100%，全局 g-MPJPE 6.44 cm，对照 CLOT 11.84 cm。真机表 VII 各任务只有三次，VIVE 提供闭环全局根位姿；这不能作为无定位设备的部署证据。


> 来源归档（ingest）

- **标题：** GLoRI：基于全局—局部参考交互的人形移动操作闭环全身跟踪
- **英文标题：** GLoRI: Closed-Loop Whole-Body Tracking with Global-Local Reference Interaction for Humanoid Loco-Manipulation
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2609.05994>
- **PDF：** <https://arxiv.org/pdf/2609.05994>
- **开源：** 截至入库日 **未见** 官方仓库（步骤 2.5：项目页/arXiv 未给出可运行代码链接）。
- **入库日期：** 2026-09-14
- **策展索引：** [wechat_shenlan_weekly_humanoid_quadruped_2026-09-14.md](../blogs/wechat_shenlan_weekly_humanoid_quadruped_2026-09-14.md)

## 核心论文摘录

### 1) 全局-局部参考交互

- 局部动作结构 + 全局目标 + 姿态误差联合跟踪。
- **对 wiki 的映射：** [../../wiki/entities/paper-glori-humanoid-loco-manipulation.md](../../wiki/entities/paper-glori-humanoid-loco-manipulation.md)

### 2) 跨注意力融合

- global-local cross attention 闭环纠错。
- **对 wiki 的映射：** [../../wiki/entities/paper-glori-humanoid-loco-manipulation.md](../../wiki/entities/paper-glori-humanoid-loco-manipulation.md)

### 3) VIVE 根定位 + G1 任务

- 搬箱与捡包真机验证。
- **对 wiki 的映射：** [../../wiki/entities/paper-glori-humanoid-loco-manipulation.md](../../wiki/entities/paper-glori-humanoid-loco-manipulation.md)

## 步骤 2.5 开源核查

- 已检索 arXiv 摘要与常见项目页关键词（GitHub/code）；**未发现**可运行官方实现。
- 若后续发布代码，应同步 `sources/repos/` 与本 wiki 页「工程实践」与「源码运行时序图」。

## 当前提炼状态

- [x] 公众号周更 ingest 映射
- [x] wiki 实体页
