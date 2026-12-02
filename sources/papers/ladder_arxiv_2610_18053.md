# LADDER: A Long-Horizon Robot Manipulation Benchmark（arXiv:2610.18053）

- **类型：** paper
- **作者：** Petko Petkov、Giuliano Albanese、Nikolay Nikolov、Luc Van Gool、Jonathan Tremblay、Danda Pani Paudel。
- **机构：** 计算机科学、人工智能与技术研究所（INSAIT）、英伟达（NVIDIA）。Tremblay 与 Paudel 共同指导。
- **版本：** arXiv:2610.18053v1，2026-10-13 提交。
- **链接：** [摘要](https://arxiv.org/abs/2610.18053v1) · [PDF](https://arxiv.org/pdf/2610.18053v1) · [HTML](https://arxiv.org/html/2610.18053v1)。
- **项目页：** [研究主页](https://ladderrobotics.ai/research) · [站点归档](../sites/ladder-project.md)。
- **官方代码：** [insait-institute/ladder](https://github.com/insait-institute/ladder) · [仓库归档](../repos/ladder-insait.md)。
- **来源沿革：** 2026-10-17 通过具身智能小站汇总发现；本次用一手来源复核并替代当时未经核实的开放状态。
- **核对范围：** 2026-12-02 阅读 v1 论文 30 页，涵盖正文 §§1–6 和附录 A–H；重点核对任务协议、表 3–4、真机图 7／表 10、效率与失败归因，以及官网研究页表格的聚合口径。
- **通读：** 已完成

## 核心摘录与映射

1. §3、附录 D：138/145 个任务由同场景同类的较短任务递增而来。整回合判定同时看所有子目标和任务约束；子目标进度独立汇报。见 [核心原理](../../wiki/entities/paper-ladder-long-horizon-benchmark.md#核心原理)。
2. §§4–5.2、表 3–4、附录 B/F–H：区分给学习型低层策略发文本子目标与工具选择；离线 VLM 掌握度、完整任务成功、进度、成本和失败分类不是同一指标。见 [实验与评测](../../wiki/entities/paper-ladder-long-horizon-benchmark.md#实验与评测)。
3. §5.3、图 7、表 10：在真机上比较三种方法；部分条件的试验时间、步数、重跑口径不同，不能据此把排序泛化为所有模型或任务。见 [局限与风险](../../wiki/entities/paper-ladder-long-horizon-benchmark.md#局限与风险)。
