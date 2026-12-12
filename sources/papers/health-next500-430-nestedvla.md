# NestedVLA（arXiv:2610.23271）：一手资料核对

- **一手原文：** <https://arxiv.org/pdf/2610.23271v1>
- **核对范围：** arXiv 固定版本，表 1–3 与 §5
- **通读：** 已完成

表 1 的 MetaWorld、ManiSkill 用 success_once，CALVIN 用 success_at_end；表 3 的 Ideal 是直接加掩码任务向量求出的上界参考。

评估技能合并时独立报告基座、可训练超网络参数与理想权重上界。

不同任务成功口径不可直接平均；稀疏理想值不是学到的模型，更不代表多真机合并效果。
