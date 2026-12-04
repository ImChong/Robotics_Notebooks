# RAPID: Architecture-Agnostic Post-Training for Real-World Humanoid Manipulation

- **作者：** Kun Song、Luyao Zhang、Wenqi Ge、Yin Zhang、Zejia Liu、Tengye Xu、Dongjie Yu、Zhen Fu、Hua Chen、Jia Pan。
- **机构：** 香港大学、逐际动力（LimX Dynamics）、代尔夫特理工大学。
- **原文：** [arXiv:2611.41658v1](https://arxiv.org/abs/2611.41658v1) · [PDF](https://arxiv.org/pdf/2611.41658v1) · [HTML](https://arxiv.org/html/2611.41658v1) · [作者项目页与演示](https://song-kun.github.io/RAPID/)。
- **核对范围：** 2026-12-04，2026-11-30 提交的 15 页预印本，§I–VI、12 幅图、表 I–VII、附录 A–B 与作者项目页。重点复核表 II/III/VI 的算力、回合及结果口径和图 7、表 V 的边界。
- **通读：** 已完成

## 阅读索引

- §III：RGB 与本体状态进入教师和学生；全身控制器与低层 PD 不等于策略推理。
- §IV/算法 1：离线行为克隆、在线策略分布下蒸馏、基于人工纠正与 IQL 的精炼。附录 A 的界依赖假设、并非安全证书。
- 表 II、III、VI：真机 LimX Oli 上的四项结果；均值按任务等权，不是池化试验。约一小时含实际交互、复位与更新，不含教师预先微调和独立成功率评估。
- §V-C/表 V：GPT-6.1 Sol 和 Fast-WAM 只在仿真 Push-T 做其他架构教师对照；度量是最大覆盖而非真机成功率。
- 附录 B：输入 224×224 RGB、45 维本体状态；16 步、49 维动作块，每块执行前 10 步，执行频率 30 Hz。

官方项目页提供论文和演示，核对时未见可运行的 RAPID 训练/部署源码、学生权重或训练数据下载入口；没有独立仿真或真机复验。
