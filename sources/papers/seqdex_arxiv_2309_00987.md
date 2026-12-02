# Sequential Dexterity: Chaining Dexterous Policies for Long-Horizon Manipulation

- **作者：** Yuanpei Chen、Chen Wang（共同一作）、Li Fei-Fei、C. Karen Liu（Stanford）。
- **发表：** CoRL 2023，PMLR 229:3809–3829。
- **原文：** [PMLR](https://proceedings.mlr.press/v229/chen23e.html) · [论文 PDF](https://proceedings.mlr.press/v229/chen23e/chen23e.pdf) · [arXiv:2309.00987](https://arxiv.org/abs/2309.00987)。
- **项目：** [作者项目页与补充视频](https://sequential-dexterity.github.io/)。
- **通读：** 已完成
- **核对范围：** PMLR 21 页正文 §1–7、附录 A–J；重点对照图 3–5、式 (1)–(2)、表 1–3 与附录 B 的真机流程。未运行仿真或真机。
- **沉淀到 wiki：** [Sequential Dexterity](../../wiki/entities/paper-sequential-dexterity.md)。

论文将子任务交接建模为状态窗口对下游策略的可行性。前向从上游成功终态采样，后向用下游可行性给上游加辅助奖励；部署复用该分数选择技能。表 1 积木仿真全类 0.46±0.03，去时序 0.38±0.04，T-STAR 0.19±0.03；表 2 工具定位仿真全类 0.60±0.04，T-STAR 0.37±0.03。表 3 真机积木单块两种设定分别 12/20、10/20，双块 5/15。真机接触插入的最后压紧为手写动作；不将真机结果延伸到工具定位或任意长程任务。
