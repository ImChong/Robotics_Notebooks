# WNM-3D（arXiv:2608.07267）

> 来源归档（paper）

- **标题：** WNM-3D
- **arXiv：** <https://arxiv.org/abs/2608.07267>
- **HTML：** <https://arxiv.org/html/2608.07267>
- **PDF：** <https://arxiv.org/pdf/2608.07267>
- **一句话说明：** 3D 场景条件闭环 VLN 世界导航模型：冻结几何编码器整合单目历史为 token，联合生成未来视角与动作，闭环 RL 优化，优于 2D 条件与强 VLM 策略。
- **评测：** GN-Bench
- **开源结论：** 待核实

- **策展来源：** [wechat_duomo_vla_weekly_trends_2026-08-10_part1.md](../blogs/wechat_duomo_vla_weekly_trends_2026-08-10_part1.md)

## 对 wiki 的映射

- [../../wiki/entities/paper-wnm-3d-vln.md](../../wiki/entities/paper-wnm-3d-vln.md)

本轮原文链接：[arXiv 2608.07267v3 PDF](https://arxiv.org/pdf/2608.07267v3)。

表 1 单目 RGB 推理下，WNM-3D 在 GN-Bench 已见/未见成功率为 88.7%/53.5%，WNM-2D 为 75.6%/45.9%；同表还有路径长度和 SPL，不能用成功率单独代表效率。表 2 的 VLN-CE R2R Val-Unseen 是另一协议。

## 本轮核对记录

- **通读：** 已完成
- **核对范围：** 通读 [arXiv 2608.07267v3 PDF](https://arxiv.org/pdf/2608.07267v3)（28 页）；核对 §§3–5、表 1/2/4 及附录训练和基准设置。未运行训练、仿真或真机。
