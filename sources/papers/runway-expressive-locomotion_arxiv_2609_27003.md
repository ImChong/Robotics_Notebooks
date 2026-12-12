# 走秀表现型行走（arXiv:2609.27003）

- **核对范围：** [arXiv 2609.27003v1 PDF](https://arxiv.org/pdf/2609.27003v1)，共 2 页；核对全文 2 页、§I–VI、图 1 和参考文献。
- **通读：** 已完成

> 来源归档（paper）

- **标题：** Learning Expressive Humanoid Locomotion from Monocular Runway Videos for Robot Fashion Shows
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2609.27003>
- **PDF：** <https://arxiv.org/pdf/2609.27003>
- **入库日期：** 2026-09-28
- **一句话说明：** 单目视频→重定向→修正→策略→Booster K1 走秀部署全流程。

## 开源状态

- **待发布**（步骤 2.5 核查，2026-09-28）

## 核心摘录

1. **策展来源：** [senlanke 周更](../../sources/blogs/wechat_senlanke_weekly_humanoid_quadruped_2026-09-21_25.md)
2. **机制：** Monocular video to expressive gait on Booster K1.

**对 wiki 的映射**

- [paper-runway-expressive-locomotion](../../wiki/entities/paper-runway-expressive-locomotion.md)

## 复核补记 · 2026-12-12

- §IV–V 的 5 m 走道在 Booster K1 实机比较；标准步态 12 步宽 5.1–11.4 cm，学习步态 23 步宽 −0.8–1.8 cm，负值表示内交叉。
- 源视频帧节拍、足底接触对齐和垂向漂移校正决定参考质量；论文用 BeyondMimic 在 Booster 栈训练，再由部署控制器跑 MuJoCo。走秀直道单平台小样本，没有转弯、多速度受控指标。
- 对 wiki 的映射：[正文](../../wiki/entities/paper-runway-expressive-locomotion.md)。
