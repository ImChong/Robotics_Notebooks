# ∇Mimic: Ultra-Efficient Humanoid Control with Differentiable Simulation / 基于可微仿真的高效人形控制：一手资料核对

- **一手原文：** <https://arxiv.org/pdf/2610.41654v1>
- **核对范围：** arXiv 固定版本，表 1–3、§8 与实现附录
- **通读：** 已完成

表 2 的 LAFAN1 消融在单 RTX PRO 6000 匹配约 1.6 小时，每配置三个种子；表 3 的 4096 个 G1 仿真世界每步耗时为另一项测量。

分开报告仿真计算吞吐、学习用时和实体控制延迟；不要把批量吞吐折成真实关节周期。

§8 当前 NablaEngine 仅支持平地 Unitree G1，不是通用任意接触或机型的可微仿真。
