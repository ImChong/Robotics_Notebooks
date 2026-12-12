# CoRe-WAM（arXiv:2609.27314）

> 来源归档（paper）

- **标题：** CoRe-WAM: Correspondence-Aligned Temporal Residuals for World Action Models
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2609.27314>
- **PDF：** <https://arxiv.org/pdf/2609.27314>
- **入库日期：** 2026-09-28
- **一句话说明：** TraceDelta：tracking 对齐历史特征到当前位置，signed feature difference 作 temporal residual；冻结 Motus 仅训 1.59M。

## 开源状态

- **待发布**（步骤 2.5 核查，2026-09-28）

## 核心摘录

1. **策展来源：** [senlanke 周更](../../sources/blogs/wechat_senlanke_weekly_manipulation_2026-09-21_25.md)
2. **机制：** Correspondence-aligned TraceDelta adapter on frozen WAM.

**对 wiki 的映射**

- [paper-core-wam-tracedelta](../../wiki/entities/paper-core-wam-tracedelta.md)

## 版本化原文复核

- **固定原文：** <https://arxiv.org/pdf/2609.27314v2>
- **核对范围：** 时序传输与残差公式、表 I–III、适配协议和物理部署。
- **通读：** 已完成

表 I 的 RoboTwin 2.0 50 任务中，CoRe-WAM clean/randomized 为 92.22%／89.60%，是相对 Motus 的 +3.56／+2.58 pp，而随机化绝对分数仍低于同表的 Fast-WAM 91.78%。StarVLA 迁移的 clean 改善 9.52 pp，但 randomized 仅 +0.21 pp。

**边界：** RoboTwin 适配仅用 clean 数据，主比较的两个分割为两种子聚合；架构迁移仍做了适配，不能把 StarVLA 结果当作直接迁移 Motus 检查点。
