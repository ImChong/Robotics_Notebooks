# Humanoid World：从仿真到真机的人形移动操作基准 | Humanoid World: A Comprehensive Benchmark for Humanoid Loco-Manipulation from Simulation to the Real World

- **原文：** [arXiv:2612.11498v1](https://arxiv.org/abs/2612.11498v1) · [PDF](https://arxiv.org/pdf/2612.11498v1) · [HTML](https://arxiv.org/html/2612.11498v1)。2026-12-07 提交，列入 2026-12-08 arXiv cs.RO 公告批次。
- **作者与机构：** Kuangji Zuo、Jiaqi Bai、Zhuoyuan Yu、Wenqi Liang 等；南洋理工大学 MARS Lab、特伦托大学、Sharpa、新加坡具身人工智能中心。
- **项目：** [官网](https://humanoidworld.github.io/) · [作者榜单](https://humanoidworld.github.io/leaderboard.html)。
- **核对范围：** v1 正文中场景重建、资产与任务、Humanoid Composer、仿真和真机评测；附录 A–F，重点交叉核对表 3–4、9–13、失败分析及官网发布入口。
- **通读：** 已完成
- **开放范围（2026-12-11）：** 官网公开论文、视频演示与榜单入口，代码按钮仍标注 `Code Soon`。未核实完整场景与资产包的下载渠道。Newton 上游开源不等于该基准已开源，本次未运行仿真或机器人。
- **物理底座：** [论文 §3.2](https://arxiv.org/html/2612.11498v1#S3.SS2)、附录 B.1 和参考文献 [40] 指向 [Newton 官方仓库](https://github.com/newton-physics/newton)，其 [Apache-2.0 许可证](https://github.com/newton-physics/newton#license)适用于 Newton 本身。本文未确认 Humanoid World 实验对应的 Newton 提交或版本。

## 证据摘录（转述）

1. §3、附录 A–B：以 LiDAR 度量几何和 3DGS 外观复原 50 个实景，以可交互资产和阶段成功条件构建任务。约 1,000 个 Newton 资产上线前经几何对齐、动力学校准及任务执行验证；资产包含刚体、铰接体、可变形物、颗粒和液体。对 wiki 的映射：流程、任务规模与物理底座。
2. §4、附录 C：编码智能体调用可复用技能，阶段验证失败可退回并修订程序；生成脚本使用的仿真特权状态与学习策略的部署输入不同。对 wiki 的映射：算法边界。
3. §5、附录 F 表 13：三个基础交互任务做零样本真机部署；脚踏垃圾桶另做仅仿真、仅 10 条真机示范、仿真后用 10 条微调三个设置。对 wiki 的映射：真机对照及误差来源。

- **长程仿真补核（§5.4，图 6）：** 七阶段跨房间取瓶，两种策略各测试 50 次，各完成 2 次；分别报告阶段进度和任务成功率。
