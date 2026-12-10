# PrototypeBench: Real-World Robot Evaluation with Reproducible Scenes, Automated Scene Switching, and Process Understanding

- **类型：** paper
- **机构：** 北京邮电大学、香港中文大学（深圳）、理想汽车、中国科学院自动化研究所、中国科学院大学
- **原文：** [arXiv 2612.13404v1](https://arxiv.org/abs/2612.13404v1) · [HTML](https://arxiv.org/html/2612.13404v1) · [PDF](https://arxiv.org/pdf/2612.13404v1)
- **项目页：** https://pbench-team.github.io/PrototypeBench/
- **代码：** https://github.com/PBench-Team/PBench-VLA-Sim
- **核对范围：** 2612.13404v1，33 页；方法、实验、局限与随文附录，重点见下列对应页。
- **通读：** 已完成

## 核心摘录

1. §3–4 与附录 A–B 区分 PBench-VLA 策略执行和 PBench-VLM 过程理解；后者还区分给定画面证据判定与全视频事件检索。固定托盘、摆位和顺序后，评测仍需保留视频和裁决依据。 对 wiki 的映射：[详情](../../wiki/entities/paper-prototypebench.md#核心原理)。
2. §5 论文报告 180 次连续换景成功；五种策略共 135 次真机试验，仿真与真机得分相关 0.81，但局部排名翻转。工程验收分别记录换场可靠性、机器人任务分和视频审计质量，不将它们合成一个成功率。 对 wiki 的映射：[详情](../../wiki/entities/paper-prototypebench.md#评测)。
3. 作者已公开可追溯入口。本次仅静态核对源码，未训练、跑仿真或部署真机。 PBench-Hardware、PBench-VLM 和 PBench-VLA-Sim 是独立组件，图中只追踪仿真。 对 wiki 的映射：[详情](../../wiki/entities/paper-prototypebench.md#工程实践)。
