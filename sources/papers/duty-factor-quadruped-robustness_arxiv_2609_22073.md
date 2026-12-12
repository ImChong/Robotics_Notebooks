# 占空比预测鲁棒性（arXiv:2609.22073）

- **核对范围：** [arXiv 2609.22073v1 PDF](https://arxiv.org/pdf/2609.22073v1)，共 8 页；核对§I–VIII、表 I–IV、图 1–4 和参考文献。
- **通读：** 已完成

> 来源归档（paper）

- **标题：** Duty Factor Predicts Robust Constrained Quadrupedal Locomotion Across Gait Types
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2609.22073>
- **PDF：** <https://arxiv.org/pdf/2609.22073>
- **入库日期：** 2026-09-28
- **一句话说明：** 在 TO+LQR、学习控制、质心 MPC 中统一分析；占空比比步态名更能预测窄梁/扰动稳定性。

## 开源状态

- **待发布**（步骤 2.5 核查，2026-09-28）

## 核心摘录

1. **策展来源：** [senlanke 周更](../../sources/blogs/wechat_senlanke_weekly_humanoid_quadruped_2026-09-21_25.md)
2. **机制：** Duty factor as cross-framework stability predictor; terrain-width-conditioned DF.

**对 wiki 的映射**

- [paper-duty-factor-quadruped-robustness](../../wiki/entities/paper-duty-factor-quadruped-robustness.md)

## 复核补记 · 2026-12-12

- §V-C 表 IV 的 Go2 实机 0.15 m 窄梁共 45 次，0.75 占空比 walk 和 trot 各 15/15，0.5 trot 为 12/15；速度横跨 0.3、0.4 和 0.5 m/s。
- 在相同梁宽及速度条件下才比较占空比。试验只覆盖 walk 和 trot，周期、摆腿轨迹和机身高度也可能交互，不宜把占空比当成唯一决定量。
- 对 wiki 的映射：[正文](../../wiki/entities/paper-duty-factor-quadruped-robustness.md)。
