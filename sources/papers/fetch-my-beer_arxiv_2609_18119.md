# Fetch My Beer（arXiv:2609.18119）

> 来源归档（paper）

- **标题：** Fetch My Beer: Synthetic-to-real Hierarchical Policy for Smooth Pick-and-place
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2609.18119v1>
- **PDF：** <https://arxiv.org/pdf/2609.18119v1>
- **项目页：** https://fetch-my-beer.github.io/
- **核对范围：** 全文 §I–VI、图 1–4、表 I–III、式 (1)–(10)；该版 PDF 没有独立附录。
- **通读：** 已完成
- **入库日期：** 2026-09-20
- **一句话说明：** 流体仿真筛选稳定轨迹 + VLM 过滤不稳定姿态；高层语言视觉给 SE(3) 目标，潜扩散控制器生成平滑动作块；仅合成示范零样本 sim-to-real 液体运输。

## 开源状态

- 论文指向项目页和配套演示；本次未能核实作者正式公开了可运行代码、完整示范或策略权重。

## 核心摘录

1. **策展来源：** [具身智能小站 11 篇盘点](../../sources/blogs/wechat_embodied_station_11_papers_constraint_control_2026-09-20.md)
2. **机制：** 合成抓取+流体仿真验证 → 分层：高层 SE(3) 目标 + 潜空间扩散密集动作块；强调 motion smoothness。

## 原文核对要点

- §V-A、表 I：仿真成功需要完成抓取和放置，且流体粒子损失低于 5%；姿态误差、峰值倾角和平方 jerk 指标只统计成功试次。域内 RVT-2 + LDP 为 80.23%，同高层的 RVT-2 + DP 为 69.74%；物体与场景同时留出时为 70.08% 对 48.42%。
- §V-C、表 II：KUKA LBR iiwa 14 R820 搭配 Robotiq 2F-140 与两台 ZED 2i，每个策略执行 30 次；合成训练的 LDP 22/30（73.33%），同高层 DP 15/30（50.00%），全量数据微调的 π0.5 为 11/30（36.67%）。少量数据 π0.5 因初步执行不稳未参加真机正式对照；真机结果不要解读成已逐粒计量溢液。
- §V-D、表 III：物体+场景留出的仿真成功率为 70.08%；移除倾角筛选与流体验证降到 54.02%，移除时间集成降到 18.37%。这些是各自的消融，而非可相加的效果。

**对 wiki 的映射**

- [paper-fetch-my-beer](../../wiki/entities/paper-fetch-my-beer.md)
