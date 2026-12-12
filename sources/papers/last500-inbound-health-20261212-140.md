# Astra on RoboMME（arXiv:2611.06184）：原文核对

- **类型：** papers
- **固定原文：** <https://arxiv.org/pdf/2611.06184v1>
- **核对范围：** arXiv v1 全文 §§1–4、附录 A–E。
- **通读：** 已完成

§3 Table 1 的三层 Astra 整体成功率是 79.13%，对比使用真值子目标的 GroundSG+Oracle 为 84.08%；每回合平均调用 Astra 3.63 次。

评测时同时报告每任务成功次数与规划、验证调用，不能拿总 token 或动作块当成调用次数。

§4 只评估完整系统，不能据此隔离历史、规划器和监控器的因果贡献。StopCube 与 InsertPeg 各 9/50。
