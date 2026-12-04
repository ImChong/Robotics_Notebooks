# RoboDojo Agent 评测与 SOLVE 条目 / RoboDojo Agent-Track Evidence for SOLVE

- **原址：** [官方仿真榜单](https://robodojo-benchmark.com/leaderboard?bench=sim) · [Agent Track 详细规则地址](https://robodojo-benchmark.com/leaderboard/agent-rule) · [官方评测规范，含 Agent Track 规则](https://robodojo-benchmark.com/leaderboard/protocol?lang=en)
- **核对日期：** 2026-12-04
- **核对范围：** 官方榜单 11 月 14 日公告、12 月 4 日榜单快照、官方规范 2026.11.29。单独规则地址未返回可读正文，以官方规范同名小节核对。
- **通读：** 已完成

- 官方公告记录该 Agent 条目为 SOLVE*，不含 Open 的版本给出 Score / SR 为 79.50 / 74.96%；普通仿真榜与 Agent 组分列，后者标星结果不作现行合规排名。标星是规则差异披露，不是在否定研究价值，也不等于逐项确认 SOLVE 偏离了哪些条款。
- Agent Track 对 Generalization、Precision、Long-Horizon、Memory 计均分，不含 Open；Score 和成功率不是同一指标。论文表 1 行则包含 Open，并在组织方选择的 seed 3 上评估 42 项任务、每项 50 回合。不能以一列覆盖另一列。
- 现行规则允许当回合使用合规观测和执行结果追加计划，但要求同一冻结系统和每回合新鲜记忆，不允许基于 RoboDojo 布局的试跑反馈迭代提交物，也不允许准备额外任务专用提示、流程或跨回合记忆。SOLVE v1 的历史评测使用先写指南和试跑笔记，不能据此主张符合现行规则。
- **Wiki：** [SOLVE 详情](../../wiki/entities/paper-solve-sparse-keyposes.md) · [RoboDojo 基准](../../wiki/entities/robodojo.md)
