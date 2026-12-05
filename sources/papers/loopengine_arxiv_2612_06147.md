# LoopEngine：从部署轨迹递归改进通用机器人策略 | LoopEngine: Recursive Self-Improvement of Generalist Robot Policies from Deployment Rollouts

- **版本：** arXiv:2612.06147v1，2026-12-03 提交
- **作者：** Bofang Jia、Runxu He、Xinyang Song 等
- **机构：** 南洋理工大学；复旦大学；北京邮电大学；新加坡国立大学；清华大学
- **arXiv：** <https://arxiv.org/abs/2612.06147v1>
- **官方 HTML：** <https://arxiv.org/html/2612.06147v1>
- **官方 PDF：** <https://arxiv.org/pdf/2612.06147v1>
- **项目页：** <https://bofangjia.github.io/LoopEngine/>
- **代码：** <https://github.com/BofangJia/LoopEngine>
- **核对范围：** 官方 PDF 共 25 页，核对正文、评测、结论及附录（§3–5、算法 1、表 1–3 与附录的训练预算、真机任务明细及后续仿真对照）；图表以官方 HTML 和 PDF 为准。
- **通读：** 已完成

## 核心摘录（归纳）

1. §3 与算法 1：阶段一自模仿，阶段二非零相对优势；跨轮参照纳入上一轮同条件结果，裁剪代理与速度空间信任域约束每阶段的移动。
2. 表 3：Franka 四项平均 48.2% 到 72.0%，三种子各 50 次；不要和另一平台上的 70.0% 到 95.0% 混用。
3. 表 11：PiPER 四个单任务等权平均 70.0% 到 95.0%；每任务每设置 20 次，重复于标准及未见摆放。
4. 附录 D：初始真人示范与物体人工布置仍存在；两轮采集 PiPER 每任务共 20 回合，Franka 共 60 回合。

## 对 wiki 的映射

- [LoopEngine：从部署轨迹递归改进通用机器人策略](../../wiki/entities/paper-loopengine.md)
