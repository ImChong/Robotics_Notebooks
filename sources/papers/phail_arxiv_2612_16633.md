# PhAIL: Real-Robot Policy Benchmarking from First Principles

- **原文：** [arXiv v1](https://arxiv.org/abs/2612.16633v1) · [PDF](https://arxiv.org/pdf/2612.16633v1) · [HTML](https://arxiv.org/html/2612.16633v1) · [作者资料](https://phail.ai/)
- **通读：** 已完成
- **范围：** arXiv v1 正文与相关实验附录，重点核对表 3、时间预算与仿真榜相关性。
- **作者/维护方：** Sergey Arkhangelskiy、Dmitry Matov、Vladimir Yakunin、Alexander Sobol（Positronic Robotics）。

## 核对记录

- 方法：在同一台面上交错调度多策略；带 L2 正则的加性对数几率模型分离能力、任务和场次效应，并按每分钟预期信息量挑选后续试验。
- 实验或发布证据：约 3,800 次 Franka FR3 真机试验，289 项是任务目录，266 项有实测；13 个系统在同一 240 秒尺度校准。GPT‑6.2 Astra 估计 81.1%，人类遥操 95.6%。22 项有测的多步任务上，自主系统估计 7.9%–36.6%，区间宽。
- 边界：区间反映论文模型与试验设置，不能外推到不同工位或时间预算。公开榜单、录像和 3D 回放，不等于开放评测实现。
