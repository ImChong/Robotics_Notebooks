# Memory as Plans: World-Action Modeling with Memory-Grounded Planning（arXiv:2609.11561）

> 来源归档

- **arXiv：** <https://arxiv.org/abs/2609.11561>
- **项目页：** https://sizhezhao.github.io/projects/MaP-WAM/
- **代码/资源：** https://github.com/aipixel/MaP-WAM
- **开源状态：** 已开源
- **入库日期：** 2026-09-11
- **索引来源：** [wechat 14篇盘点](../blogs/wechat_embodied_station_14_papers_dexterous_wm_humanoid_2026-09-11.md)
- **一句话说明：** 多模态情景记忆转分段语言—视觉计划；RMBench 83.3%、真机 78.0%。

**对 wiki 的映射：** [paper-map-wam](../../wiki/entities/paper-map-wam.md)

## 版本化原文复核

- **固定原文：** <https://arxiv.org/pdf/2609.11561v1>
- **核对范围：** 记忆条件规划、执行进度校准、表 1–2、图 5 效率及局限。
- **通读：** 已完成

RMBench 表 1 的九任务平均 83.3%，LingBot-VA 77.1%；Rearrange Blocks 单项却是 66% 对 100%。表 2 选三项任务单独消融，完整模型平均 96.7%，去进度条件 54.0%，不可用作全 RMBench 平均。

**边界：** 依赖现有基准提供任务分段结构；非分段示范的自动识别尚未验证。计划—观测对齐用训练外的轻量校准，视觉复杂变化或遮挡可能使进度估计偏移。
