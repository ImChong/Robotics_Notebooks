# Reactive Diffusion Policy: Slow-Fast Visual-Tactile Policy Learning for Contact-Rich Manipulation

- **类型：** 论文原文
- **原文：** <https://arxiv.org/html/2503.02881v3>
- **通读：** 已完成
- **核对范围：** 正文的方法、TactAR、三项真机任务、表 II–IV、局限及附录 C–I 的触觉表征、消融、用户研究和推理超参数。

## 原文核对

0.5–1 秒量级的慢策略更新与快触觉反馈不是同一频率。实验中慢策略预测 12 FPS 的动作序列；不对称 tokenizer 以 24 FPS 读取触觉/力并更新动作。削皮表 II 汇总平均分视觉 DP 0.44、RDP（力）0.95，不能称为 95% 通用任务成功率。论文局限于单任务、双指夹爪及只在快路利用触觉/力而非高频视觉。

对应[知识页](../../wiki/entities/paper-sa-2503-02881-reactive-diffusion-policy-slow-fast-visual-tacti.md)。
