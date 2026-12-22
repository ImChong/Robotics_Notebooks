# ExecWorld: Sim-Ready World Modeling from Embodied Videos via Task-Execution Feedback

- **类型：** paper
- **机构：** 哈尔滨工业大学
- **作者：** Zikai Wang、Zhilu Zhang、Zhixiong Ma、Hongzhi Zhang、Hui Li、Wangmeng Zuo
- **日期：** 2026-12-18（arXiv v1 投稿）
- **arXiv：** [2612.31059v1](https://arxiv.org/abs/2612.31059v1)
- **原文：** [HTML](https://arxiv.org/html/2612.31059v1) · [PDF](https://arxiv.org/pdf/2612.31059v1)
- **核对范围：** arXiv v1 HTML § 1–5、表 1–3、图及附录 A–C。另核对官方项目页及其代码入口，见下方配套归档。
- **项目配套：** [官方网站归档](../sites/execworld.md) · [实现待发布仓库](https://github.com/ExecWorld/execworld)
- **通读：** 已完成

## 原文要点

- 方法：从具身视频建场景后，同时执行演示任务和额外探测任务，以执行证据修正仿真和策略。
- 结果：Video2World 上 V2WScore 68.14，世界构建成功 100%，仿真操作成功 58.8%，三种指标口径不同。V2W-18（6 易、12 难）同预算下操作 72.2%，Real2Gym 38.9%。
- 证据边界：对齐功能约束可能以几何尺寸偏差为代价；小子集按人工精修参考分层选取。论文没有据此验证真机部署，V2WScore 也不是概率。
- **对 wiki 的映射：** [ExecWorld：用操作执行反馈修正视频重建仿真](../../wiki/entities/paper-execworld.md)
