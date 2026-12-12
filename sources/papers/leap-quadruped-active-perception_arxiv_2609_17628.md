# LEAP（四足主动感知）（arXiv:2609.17628）

> 来源归档（paper）

- **标题：** LEAP: Learning Emergent Active Perception for Quadruped Navigation
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2609.17628>
- **PDF：** <https://arxiv.org/pdf/2609.17628>
- **入库日期：** 2026-09-20
- **一句话说明：** 连续深度图融合为视线无关 egocentric 信念地图；仅通过任务难度递增使凝视控制涌现；成功率 92.7% 接近 Oracle。

## 开源状态

- **待发布**（步骤 2.5 核查，2026-09-20）

## 核心摘录

1. **策展来源：** [senlanke 周更](../../sources/blogs/wechat_senlanke_weekly_humanoid_quadruped_2026-09-14_18.md)
2. **机制：** Depth → view-invariant belief map; emergent gaze via progressive task difficulty.

**对 wiki 的映射**

- [paper-leap-quadruped-active-perception](../../wiki/entities/paper-leap-quadruped-active-perception.md)

## 固定原文核对

- **原文版本：** <https://arxiv.org/pdf/2609.17628v1>（9 页）
- **核对范围：** §I–VI、主动感知输入和地图表示、表 I–III、图 6 生成条件。
- **通读：** 已完成

表 II 100 个未见布局、每成功率行有五种子，学习视线 92.7±0.5%、扫视 74.2±3.3%、固定 34.5±1.6%。表 III 是全身转移到 MuJoCo，不能写成实体机器人通过率。

边界：这是仿真证据；可见性、状态估计、深度噪声和全身低层约束的跨硬件迁移仍需实测。
