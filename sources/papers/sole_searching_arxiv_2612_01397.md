# SOLE Searching: Simulated Foot Drops for Perceptive Humanoid Locomotion

- **作者：** Shivam Sood、Viswesh Nagaswamy Rajesh、Somnath Sendhil Kumar、Sangkyung Kwak、Jeric Lew、Srujan Deolasee、JungEun Kim、Chengyang He、Jonathan Huang、Guillaume Sartoretti。
- **机构：** 新加坡国立大学 MARMot Lab 与 General Robotics。
- **原文：** [arXiv:2612.01397v1](https://arxiv.org/abs/2612.01397v1) · [PDF](https://arxiv.org/pdf/2612.01397v1) · [HTML](https://arxiv.org/html/2612.01397v1)。
- **项目：** [网页仿真与实机视频](https://genrobo.github.io/SOLE/) · [General Robotics 官方博客](https://www.generalrobotics.company/post/sole-searching-teaching-a-humanoid-where-its-safe-to-step)。
- **核对范围：** 2026-12-04，25 页 v1 的 §§1–5 及附录 A–K；重点复核表 2–4、13、图 2、7、15。以 arXiv 为正文和作者拼写依据。
- **通读：** 已完成

## 阅读索引

- §3 及附录 B–G：800 万次模拟落足，落足分类与机载感知监督，冻结编码器后的策略训练。
- 表 2/3：34 种地形仿真，HARD 是 12 种对落足敏感地形的最高两级；新旧系统的传感器/训练器条件不完全相同，再看同训练器消融。
- 表 4 与附录 I–J：真实 G1 各任务试验与板端时延，区别于 MuJoCo 二次仿真；移动托盘仿真微调不是实机数据。
