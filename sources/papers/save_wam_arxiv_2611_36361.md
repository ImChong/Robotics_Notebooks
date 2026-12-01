# SAVE-WAM: Speculative Action Verification with Environment Feedback for Asynchronous World-Action Models

- **类型：** paper
- **作者：** Ruiqi Xie、Tianchen Zhao、Yiran Shi、Feng Gao、Chao Yu、Qingmin Liao、Yu Wang
- **机构：** 清华大学、跨步智能（Striding AI）
- **版本：** arXiv:2611.36361v1，2026-11-26
- **链接：** [摘要](https://arxiv.org/abs/2611.36361v1) · [PDF](https://arxiv.org/pdf/2611.36361v1) · [HTML](https://arxiv.org/html/2611.36361v1)
- **核对范围：** v1 全文 28 页，§1–6、附录 A–C、表和图；重点核对速度残差、流水时间对齐、延迟口径与真机分母。未复现实验。
- **通读：** 已完成
- **开放状态：** 截至 2026-12-01，未核实官方独立代码、检查点或任务数据；文中引用的底座与框架并非 SAVE-WAM 的实现发布。

## 核心摘录与映射

1. §4.1–4.2、附录 A：将原异步策略提议视作草稿，使用新观测一次速度场前向近似重跑多步去噪的 oracle。对 wiki 的映射：[核心原理](../../wiki/entities/paper-save-wam.md#核心原理)。
2. §4.3、附录 B：已提交动作执行时提前验证下一小段，二段窗口做时间对齐，拒绝则启动重规划。对 wiki 的映射：[核心原理](../../wiki/entities/paper-save-wam.md#核心原理)。
3. §5、附录 C：分开记录仿真 50 项的成功率和有效块大小，与真机每配置十次且仅计成功的耗时。对 wiki 的映射：[实验与结果](../../wiki/entities/paper-save-wam.md#实验与结果)。
