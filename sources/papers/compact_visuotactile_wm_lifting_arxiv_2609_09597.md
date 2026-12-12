# Compact Visuotactile WM（arXiv:2609.09597）

> 来源归档（ingest）

- **标题：** 用于抓取提升的紧凑视觉触觉世界模型
- **英文标题：** Compact Visuotactile World Models for Lifting: Prediction, Reward Alignment, and Force Constraints
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2609.09597>
- **PDF：** <https://arxiv.org/pdf/2609.09597>
- **开源：** 截至入库日 **未见** 官方仓库（步骤 2.5：项目页/arXiv 未给出可运行代码链接）。
- **入库日期：** 2026-09-14
- **策展索引：** [wechat_shenlan_weekly_manipulation_2026-09-14.md](../blogs/wechat_shenlan_weekly_manipulation_2026-09-14.md)

## 核心论文摘录

### 1) ~650k 参数视觉触觉 WM

- 动作条件紧凑模型。
- **对 wiki 的映射：** [../../wiki/entities/paper-compact-visuotactile-wm-lifting.md](../../wiki/entities/paper-compact-visuotactile-wm-lifting.md)

### 2) WM/BC/IQL/力反馈对照

- 系统比较学习范式。
- **对 wiki 的映射：** [../../wiki/entities/paper-compact-visuotactile-wm-lifting.md](../../wiki/entities/paper-compact-visuotactile-wm-lifting.md)

### 3) 预测好≠策略好

- 奖励对齐与力约束关键。
- **对 wiki 的映射：** [../../wiki/entities/paper-compact-visuotactile-wm-lifting.md](../../wiki/entities/paper-compact-visuotactile-wm-lifting.md)

## 步骤 2.5 开源核查

- 已检索 arXiv 摘要与常见项目页关键词（GitHub/code）；**未发现**可运行官方实现。
- 若后续发布代码，应同步 `sources/repos/` 与本 wiki 页「工程实践」与「源码运行时序图」。

## 当前提炼状态

- [x] 公众号周更 ingest 映射
- [x] wiki 实体页

## 作者全文核对

- **固定全文：** <https://arxiv.org/pdf/2609.09597v2>
- **核对范围：** 7 页作者全文；方法、实验协议、结果与适用边界，表格或补充细节见下。
- **通读：** 已完成

v2 表 I 每域是相同 30 个环境，Model 与 Model+guard 的联合成功率相同；ID 93.3% 高于 Reactive 73.3%，而 Combined OOD 53.3% 低于 Reactive 70.0%。联合成功、严格举升与力超限分列。

力预报校准是在固定回合上做，策略和分布迁移下覆盖率只是经验观测；较好比较只在该模拟协议成立。
