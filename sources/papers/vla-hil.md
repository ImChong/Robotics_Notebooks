# VLA-HIL: Hardware-Aware Closed-Loop Evaluation of VLA Policies on Embedded Platforms

- **类型：** paper
- **机构：** 图尔库大学
- **原文：** [arXiv 2612.13613v1](https://arxiv.org/abs/2612.13613v1) · [HTML](https://arxiv.org/html/2612.13613v1) · [PDF](https://arxiv.org/pdf/2612.13613v1)
- **代码：** https://anonymous.4open.science/r/VLA_HIL-4886/
- **核对范围：** 2612.13613v1，7 页；方法、实验、局限与随文附录，重点见下列对应页。
- **通读：** 已完成

## 核心摘录

1. §II 与 §IV–V 用真实 Jetson Orin NX 执行策略，闭环执行对象是 Isaac Sim 内的仿真机器人；延迟、成功率、能耗、完成时间与 jerk 可配对记录，任务与初始化种子保持一致时再对照平台。 对 wiki 的映射：[详情](../../wiki/entities/paper-vla-hil.md#核心原理)。
2. 表 I，同一策略每平台每任务 100 次：RTX 5090 与 Orin NX 分别抓取 67% 与 47%、推动 45% 与 10%，抓取平均推理由 177.03 ms 升至 858.34 ms。DVFS 对推动表现不单调。这里是真计算硬件，不是真机械臂部署。 对 wiki 的映射：[详情](../../wiki/entities/paper-vla-hil.md#评测)。
3. 论文所列匿名源码入口返回 HTTP 401，无法静态核对。 对 wiki 的映射：[详情](../../wiki/entities/paper-vla-hil.md#工程实践)。
