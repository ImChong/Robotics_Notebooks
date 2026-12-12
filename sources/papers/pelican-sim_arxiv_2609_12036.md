# Pelican-Sim 1.0: A General World Model Simulator for Embodied Intelligence（arXiv:2609.12036）

- **核对范围：** [arXiv:2609.12036v1 全文](https://arxiv.org/pdf/2609.12036v1)（PDF 27 页）；v1 正文及给出的动作表示、评测与应用协议，重点核对 §5 对模型、评分器与下游优化器的区分。
- **通读：** 已完成

**复核要点：** §5 指出视频模拟器给出预测画面，微调 VLM 评估器再根据任务条件提供信号，由外部算法做选择或更新。应把视频预测分数、策略排名一致性和真机实际成功率拆开，不用单一 VLM 分数替代闭环硬件验证。


> 来源归档

- **arXiv：** <https://arxiv.org/abs/2609.12036>
- **项目页：** https://zoushilong1024.github.io/Pelican-Sim1.0/
- **代码：** <https://github.com/ZouShilong1024/Pelican-Sim1.0>
- **开源状态：** 部分开源（占位仓已公开，训练/权重待发布；步骤 2.5 核查 2026-09-15，见 [`sources/sites/pelican-sim-1.md`](../sites/pelican-sim-1.md)）
- **入库日期：** 2026-09-14
- **索引来源：** [wechat_embodied_station_11_papers_vla_tamp_planning_2026-09-14.md](../blogs/wechat_embodied_station_11_papers_vla_tamp_planning_2026-09-14.md)
- **一句话说明：** 28 维统一动作空间 + URDF 渲染动作视频 + 稀疏 MoE + 四步 rollout；约百万轨迹上支持数据生成、策略评测、动作选择与策略改进。

**对 wiki 的映射：** [paper-pelican-sim](../../wiki/entities/paper-pelican-sim.md)
