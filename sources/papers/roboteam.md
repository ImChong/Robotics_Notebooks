# RoboTeam: Benchmarking Vision-Based Multi-Agent Control of Many Robot Arms in Real Time

- **类型：** paper
- **机构：** 香港科技大学、微软
- **原文：** [arXiv 2611.22138v2](https://arxiv.org/abs/2611.22138v2) · [HTML](https://arxiv.org/html/2611.22138v2) · [PDF](https://arxiv.org/pdf/2611.22138v2)
- **项目页：** https://changxuanfan.github.io/RoboTeam/
- **代码：** https://github.com/changxuanfan/RoboTeam
- **核对范围：** 2611.22138v2，20 页；方法、实验、局限与随文附录，重点见下列对应页。
- **通读：** 已完成

## 核心摘录

1. §3–4 固定相机与机器人工具，比较单体、层级、去中心化和自适应分工；36 项任务跨搬运、拼图、接力、旋钮四类，工位有 4–16 条机械臂。工具调用间等待也消耗仿真时间。 对 wiki 的映射：[详情](../../wiki/entities/paper-roboteam.md#核心原理)。
2. 论文图 1 示例对比只提供机器人工具与追加代码工具时完成 13/36 与 28/36；不能脱离对应模型、配置与预算解释。长期任务要同时报任务完成、耗时、模型调用和控制碰撞。全为仿真；日志数据部分仍标为待发布。 对 wiki 的映射：[详情](../../wiki/entities/paper-roboteam.md#评测)。
3. 作者已公开可追溯入口。本次仅静态核对源码，未训练、跑仿真或部署真机。 对 wiki 的映射：[详情](../../wiki/entities/paper-roboteam.md#工程实践)。
