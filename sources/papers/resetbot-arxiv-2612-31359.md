# Mimic-Free Humanoid Loco-Manipulation via Agentic Reset Synthesis

- **类型：** paper
- **原文：** [arXiv:2612.31359v1 HTML](https://arxiv.org/html/2612.31359v1) · [PDF](https://arxiv.org/pdf/2612.31359v1)
- **作者：** Yifan Lin、Bowen Li、Ziyong Ma、Patrick Yin、Wenshan Wang、Sebastian Scherer
- **机构：** 卡内基梅隆大学、多伦多大学、华盛顿大学
- **核对日期：** 2026-12-22
- **核对范围：** arXiv v1 全文 §I–VI、图 1–7 与式 (1)–(6)，含对照、真机与局限；未列独立附录。论文列出的项目页 2026-12-22 复查为 HTTP 404，未能读取。
- **通读：** 已完成

## 摘录与核验

- **接口与方法：** 让编程代理在仿真构造承力接触的中间状态，恢复关节命令偏置及控制器历史，用冻结的五连杆跟踪器辅助 RL 探索。
- **结果口径：** 对照同位姿切换控制器目标偏置；真机用 G1 和动作捕捉。17/26 的实机分母明确，不能与训练分布的曲线合并。
- **工程限制：** 大规模训练条件不说明小显卡可复现。真机结果只覆盖一个任务；负载下跟踪误差与手–箱摩擦仍是迁移风险。任务自身未用专属参考动作，不等于冻结 BFM 没有运动跟踪预训练。未核验论文所列项目页及 ResetBot 官方代码。

## 关联材料

- [独立详情](../../wiki/entities/paper-resetbot.md)

