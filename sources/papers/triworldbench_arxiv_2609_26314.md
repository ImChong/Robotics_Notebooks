# TriWorldBench: A Tri-View Consistency Perspective on Embodied World Models

- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2609.26314>
- **项目页：** <https://huggingface.co/datasets/TriWorldBench/Dataset>
- **代码：** <https://github.com/TriWorldBench/TriWorldBench>
- **入库日期：** 2026-09-23
- **索引来源：** [具身智能小站 12 篇盘点](../blogs/wechat_embodied_station_12_papers_collab_wm_2026-09-23.md)（<https://mp.weixin.qq.com/s/ZYnIkrJ-9H5KQw2z-AT0qQ>）
- **一句话说明：** 500 episode / 50 双臂任务 / 19 指标检查 head 与双 wrist 预测是否描述同一动作与物体状态。

## 核心摘录

1. 500 episode / 50 双臂任务 / 19 指标检查 head 与双 wrist 预测是否描述同一动作与物体状态。
2. 分视角评测易漏掉「三路是否同一世界」；TriWorldBench 把三视角一致性当作 embodied WM 的一等指标。
3. 19 项指标覆盖语义、几何与动作对齐；具体分数以 benchmark 文档为准。

## 对 wiki 的映射

- 实体页：[`wiki/entities/paper-triworldbench.md`](../../wiki/entities/paper-triworldbench.md)
- 技术地图：[`wiki/overview/collab-wm-12-papers-technology-map.md`](../../wiki/overview/collab-wm-12-papers-technology-map.md)

## 固定原文复核 · 2026-12-12

- **原文：** <https://arxiv.org/html/2609.26314v1>
- **核对范围：** HTML v1 全文、表 1 的 19 指标、图 1–2 与基准应用。
- **通读：** 已完成

- **结果边界：** 头相机、左右腕相机组成同步三视图；单视角合理性、跨视角一致性与任务一致性不是同一量。参考动作阶段用于挑选同步关键帧。
- **复核注意：** 基准不要求三机位的像素外观相同；遮挡、视差和腕部运动应由符合几何和事件状态的证据判分。
