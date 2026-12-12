# Beyond Noise Steering: Dual-Latent Space Reinforcement Learning for Generative Robot Policy（arXiv:2609.11270）

> 来源归档

- **arXiv：** <https://arxiv.org/abs/2609.11270>
- **项目页：** https://github.com/xianchaoxiu/DLSRL
- **代码/资源：** https://github.com/xianchaoxiu/DLSRL
- **开源状态：** 已开源
- **入库日期：** 2026-09-11
- **索引来源：** [wechat 14篇盘点](../blogs/wechat_embodied_station_14_papers_dexterous_wm_humanoid_2026-09-11.md)
- **一句话说明：** 冻结生成器下同时学习噪声与动作表示双 latent；RoboMimic 与 LIBERO 在线适配。

**对 wiki 的映射：** [paper-dlsrl](../../wiki/entities/paper-dlsrl.md)

## 一手全文核对

- **固定原文：** <https://arxiv.org/pdf/2609.11270v1>
- **核对范围：** §III–V、图 2–6、表 I、双 latent 消融。
- **通读：** 已完成

冻结生成器；在线 actor 同时给出初始噪声和用于改动中间动作表征的 latent，适配器特征在生成过程中注入。RoboMimic 与 LIBERO 是仿真端任务，结论不表示真机器人或任意生成器同样获益。

工程边界：固定上游策略、分开记录初始噪声与特征注入幅度；表 I 的试次内收敛速度不能直接换算为现场部署延迟。

[对应节点](../../wiki/entities/paper-dlsrl.md)。
