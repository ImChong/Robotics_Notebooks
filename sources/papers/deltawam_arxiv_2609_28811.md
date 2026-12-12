# DeltaWAM: Delta World Action Models for Bimanual Manipulation（arXiv:2609.28811）

> 来源归档

- **arXiv：** <https://arxiv.org/abs/2609.28811>
- **PDF：** <https://arxiv.org/pdf/2609.28811>
- **项目页：** https://aigeeksgroup.github.io/DeltaWAM
- **代码：** https://github.com/AIGeeksGroup/DeltaWAM
- **开源状态：** 已开源
- **入库日期：** 2026-09-27
- **索引来源：** [公众号 12 篇](../blogs/wechat_embodied_station_12_papers_recover_wam_2026-09-27.md)

**公众号要点：** 预测视觉 delta 而非整帧重建，配合 delta 动作更新，降低 WAM 推理成本。

**对 wiki 的映射：** [paper-deltawam](../../wiki/entities/paper-deltawam.md)

## 版本化原文复核

- **固定原文：** <https://arxiv.org/pdf/2609.28811v1>
- **核对范围：** 正文三流结构、式及表 I–IV、真机图 6、局限。
- **通读：** 已完成

表 I 分前五个任务和补充五个任务。前五组默认 10 步时，DeltaWAM+SDM clean/random 为 82.8%／86.6%，Fast-WAM 86.2%／79.0%。表 II 单步重测另为 71.6%／69.6% 与 72.8%／69.0%；同口径单块推理 76.76 ms 与 121.02 ms。

**边界：** 真机为三项任务，每策略每任务 20 轮；进度累计分母是各阶段合计 140，不能当 140 个完整任务。仿真两组共十项也不是 RoboTwin 50 项完整套件。
