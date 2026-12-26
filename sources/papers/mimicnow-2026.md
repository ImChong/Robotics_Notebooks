# MimicNow: Full-Coverage, Large-Scale Motion Tracking in Minutes via World-Model Curricula

- **类型：** paper
- **作者：** Yen-Jen Wang、Shuying Deng、Haozhe Jiang、S. Shankar Sastry、Haozhi Qi、Pieter Abbeel（后二人等量指导）
- **机构：** 加州大学伯克利分校、芝加哥大学；论文明确该工作不关联 Amazon。
- **原文：** <https://arxiv.org/abs/2612.39768v1> · <https://arxiv.org/html/2612.39768v1> · <https://mimicnow.github.io/mimicnow-paper.pdf>
- **版本：** 作者官网 19 页 PDF（PDF 元数据 2026-12-23，现已核对 arXiv v1；未核实会议录用）；SHA-256 `f13f408c0925a41220fd9df4aa58985668ffac6f50a596c47e5898a614acbf6f`
- **项目：** <https://mimicnow.github.io/>
- **代码：** <https://github.com/wangyenjen/MimicNow>
- **核对范围：** 摘要、§I–VI、Algorithm 1、Fig.1–9、Table I–XVIII、Appendix A–F、致谢与参考文献；结合官方 README、配置与核心实现核对。
- **通读：** 已完成
- **入库日期：** 2026-12-24

## 核心摘录（归纳）

1. 训练期以冻结的策略和动力学世界模型快速筛查整库，再用物理仿真失败/访问统计做 Thompson sampling，不能用预测结果替代最终物理评测。引入状态续接重置保留漂移、严格左右镜像等变缓解尾部失败。对 wiki 的映射：[核心机制](../../wiki/entities/paper-mimicnow.md)。
2. 因模型在自接触附近的梯度准确性下降，策略想象阶段增加软间隙惩罚（腿间 5 cm、其余非结构性可碰撞对 1 cm），不改 critic / 评测回报；离线拟合 LegGapNet/BodyGapNet 时间不计入 900 s。对 wiki 的映射：[可靠区屏障](../../wiki/entities/paper-mimicnow.md)。
3. 全库 129,514 条是已训练的 BONES-SEED 重定向子集，物理仿真从首帧播完，骨盆高度差超过 0.25 m 或姿态矩阵竖直分量差超过 0.8 则失败。10 个独立训练种子全部零失败；并不表示关节完全一致或无自接触。初始姿态修正 P_init 作用于 305 个片段（包括全部 231 个首帧腿部网格重叠片段）。对 wiki 的映射：[实验与结论](../../wiki/entities/paper-mimicnow.md)。

## 核对范围中的数值和边界

- Table I、XIII：单 RTX 5090、900 s，10/10 训练零失败，R=0.9535±0.0009；去筛查失败 18.8±4.5（0/5），无屏障 17.2±6.3（0/5）；SuperMimic 双 H100 9.8 h 的报告 19.6 GPU-hours，与本工作 0.25 GPU-hours 相差 78.4 倍，GPU 型号不同。
- Table III、IX、XII：屏障令自接触步比从 13.75% 降到 0.24%，局部 MPJPE 从 19.4 增到 21.4 mm；极端最差 0.01% 片段的平均回报从 0.347 增至 0.633。末尾失败比均值更敏感。
- Appendix C、E：每次世界模型筛查 28.9 s（159,040 窗），单次物理整库评测 314.5±4.8 s；第 1 轮筛出 12.6% 片段、捕获五种子 332 个物理真失败中的 97%，精度约 0.4%。后续 4–5 轮，不是所有预测失败都真实发生。
- Appendix D：仅在评估关闭 P_init 时 10 个种子累计 11 次失败，全落在 4 个初始重叠片段；129,283 个不重叠片段仍全过。训练协议不是完全统一，基线遵循其原生初始化方式。
- §V-D 的真机为 G1 单策略 50 Hz 的七类动作示例（Fig.1、8），未给全库真机逐条试验与成功率；Appendix F 仅给四种 Dyna/TD3 配置的 15 分钟反例，并非 TD3 普遍无法学习。
- 官网及源码公开性：[项目归档](../sites/mimicnow-project.md)、[仓库归档](../repos/mimicnow.md)；作者的 900 s 使用预热后的缓存，精确129,514条索引及10个种子EMA权重现已发布；门控原始数据仍需授权。

## 2026-12-26 复核

正式 arXiv:2612.39768v1 的正文 I–VI、Algorithm 1、Appendix A–F、Table I–XVIII 逐节核对：900秒预算、10种子、失败门槛、32步 BPTT、8步动力学、原地几何约束、评价时间和旧作者PDF核心指标一致。官方公布完整十个seed checkpoint及数字索引属代码发布更新，不是新增真机全库实验。未下载权重或门控数据。
