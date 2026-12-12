# FMHP（arXiv:2609.17946）

- **核对范围：** [arXiv 2609.17946v1 PDF](https://arxiv.org/pdf/2609.17946v1)，共 8 页；核对§I–VI、表 I–IV、图 1–6 和参考文献。
- **通读：** 已完成

> 来源归档（paper）

- **标题：** Feedback-Modulated Harmonic Policies for Quadruped Locomotion
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2609.17946>
- **PDF：** <https://arxiv.org/pdf/2609.17946>
- **入库日期：** 2026-09-20
- **一句话说明：** 指令条件傅里叶级数生成关节基准轨迹；状态反馈在线调节偏置、谐波增益、频率与相位；Go2 暂定 3.67 m/s。

## 开源状态

- **待发布**（步骤 2.5 核查，2026-09-20）

## 核心摘录

1. **策展来源：** [senlanke 周更](../../sources/blogs/wechat_senlanke_weekly_humanoid_quadruped_2026-09-14_18.md)
2. **机制：** Command-conditioned Fourier series base + online feedback modulation.

**对 wiki 的映射**

- [paper-fmhp-quadruped-harmonic-policies](../../wiki/entities/paper-fmhp-quadruped-harmonic-policies.md)

## 复核补记 · 2026-12-12

- §V 的 3.67 m/s 是机载估计峰值；负载试验最高增加 5.883 kg，不能把两者写成同一回合。表 IV 记录超出守卫阈值的动作，不是跌倒计数。
- 比较谐波策略和直接输出时固定指令阶梯与截取区间。Full 与 Rate + Slip 同时改了多项训练代价，实机电池功率差不能归于单独的滑移项；训练代理不等于真实电池瓦数。
- 对 wiki 的映射：[正文](../../wiki/entities/paper-fmhp-quadruped-harmonic-policies.md)。
