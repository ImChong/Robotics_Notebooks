# Embodied MM Grounding（3DGS）（arXiv:2608.10756）

> 来源归档（paper）

- **标题：** Embodied Multimodal Grounding for Open-Vocabulary Mobile Manipulation via Semantic 3D Gaussian Splatting
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2608.10756>
- **PDF：** <https://arxiv.org/pdf/2608.10756>
- **入库日期：** 2026-10-01
- **一句话说明：** 多角度更新带语义的三维高斯地图，用于开放词汇定位、避障与站位选择，再交给动作模型，缓解遮挡与视角变化。

## 开源状态

- **待核实**（步骤 2.5 核查，2026-10-01）

## 核心摘录

1. **公众号章节：** 空间感知/类 Agent（[多模空间第二篇盘点](../blogs/wechat_duomo_vla_weekly_trends_2026-08-10_part2.md)）
2. **机构：** 香港科技大学（广州）；美的集团；香港科技大学
3. **文内评测：** Alicia-D 臂 + Unitree Go2 Edu 四足实机
4. **导读要点：** 移动操作需语言–视觉–3D–可行性统一；单视角 VLA 易定位错误。

## 对 wiki 的映射

- [paper-embodied-multimodal-grounding-3dgs-mobile-manipulation](../../wiki/entities/paper-embodied-multimodal-grounding-3dgs-mobile-manipulation.md)
- [第二篇技术地图](../../wiki/overview/vla-weekly-trends-2026-08-10-part2-technology-map.md)

## 官方全文核对

- **固定原文：** <https://arxiv.org/pdf/2608.10756v1>
- **核对范围：** §1–5、表 1–4、消融和运行开销、限制。
- **通读：** 已完成

表 1 的真机长程任务每法 50 次，完整方法 30/50、PointVLA 20/50、DexVLA 14/50；完整方法 95% Wilson 区间 46.2%–72.4%。实验每项适配用 10 条真机示范。

工程读法：腕相机四视图更新局部语义高斯。从目标热图、障碍与紧凑语义渲染和目标相对姿态得到条件向量，仅注入最后五个扩散块；不要把场景构建延迟计入仅策略调用后又拿后者作为端到端时延。
