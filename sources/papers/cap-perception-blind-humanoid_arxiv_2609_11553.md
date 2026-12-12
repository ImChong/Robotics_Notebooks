# CAP: Continuously Adaptive Perception-Blind Humanoid Locomotion via Learned Denoising（arXiv:2609.11553）

- **核对范围：** [arXiv 2609.11553v1 PDF](https://arxiv.org/pdf/2609.11553v1)，共 20 页；核对正文 §1–5、表 1–2、相关图、附录的输入及试验设置。
- **通读：** 已完成

> 来源归档

- **arXiv：** <https://arxiv.org/abs/2609.11553>
- **项目页：** https://hoshi-no-ai.github.io/CAP/
- **代码/资源：** https://github.com/Hoshi-No-Ai/CAP（占位；README 标明 Code coming soon）
- **开源状态：** 待发布（2026-09-17 再核：README 仍 *Code coming soon*；训练/部署代码未发布）
- **入库日期：** 2026-09-11
- **再核日期：** 2026-09-17
- **索引来源：** [wechat 14篇盘点](../blogs/wechat_embodied_station_14_papers_dexterous_wm_humanoid_2026-09-11.md)
- **一句话说明：** 去噪世界模型 + 本体感觉 VAE 供给单一策略；Unitree G1 部分遮挡下平滑退化。

**对 wiki 的映射：** [paper-cap-perception-blind-humanoid](../../wiki/entities/paper-cap-perception-blind-humanoid.md)

## 复核补记 · 2026-12-12

- 真机每地形每条件 5 次；无遮挡 20/20、部分遮挡 19/20、全遮挡 5/20，后者仅楼梯 5/5，其余平台、沟和混合场景均 0/5。
- 单策略通过共活跃感知和本体支路平滑降级，不等于全盲仍能跨需外感的障碍；深度去噪也不能代替相机外参漂移检测。
- 对 wiki 的映射：[正文](../../wiki/entities/paper-cap-perception-blind-humanoid.md)。
