# Skill2Env Harbor Hub 数据集发布核查

- **完整公开数据：** [skill2env/skill2env](https://hub.harborframework.com/datasets/skill2env/skill2env)，页面版本 1.0.1 / revision 2，7,496 tasks，Public。
- **轻量集：** [skill2env/skill2env-lite](https://hub.harborframework.com/datasets/skill2env/skill2env-lite)，页面版本 2.0.0 / revision 2，1,508 tasks，Public，较易/中等子集。
- **核对日期：** 2026-12-31；两个官方页面均能读取任务数、版本与可见性；未下载全量任务或执行容器。
- **论文与数据区别：** v1 §3.3 实验使用 7,971 任务，公开初始数据由 Kimi-K3-max 按同流程重建，筛掉一些来源 Skills。与论文的 2,400 训练子集、79 项人工核验 S2EBench 分开。论文结论称发布 S2EBench，但官方仓库和上述两个数据入口未找到单独可核实的该基准包；不声称公开完整复现链。
- **许可：** 官方 README 描述公开数据为 open licensed；每个 Skill 与资产保留原许可，下载/商用前逐项核对。
- **训练/下载：** 作者 Hub 页面列 `harbor download skill2env/skill2env`，`harbor run -d skill2env/skill2env`；此处仅核查入口，不执行。
- [论文归档](../papers/skill2env-arxiv-2612-31936.md) · [生成器代码归档](../repos/nvlabs-skill2env.md)
