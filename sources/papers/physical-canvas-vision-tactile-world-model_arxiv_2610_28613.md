# Physical Canvas（arXiv:2610.28613）

> 来源归档（paper）

- **标题：** Physical Canvas: A Vision Tactile World Model For Robot Policy Evaluation And Learning
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2610.28613>
- **PDF：** <https://arxiv.org/pdf/2610.28613>
- **作者：** Zebin Xing, Yuhang Zheng, Yupeng Zheng, Yichen Zhang, Zichen Li, Shangqing Zhou, Yujie Zang, Yuchen Liu, Zhongpu Xia, Haoran Li, Qichao Zhang
- **arXiv 评论栏：** （无）
- **外链：** <https://zebinx.github.io/PhysCanvas_HomePage/>
- **入库日期：** 2026-10-26
- **一句话说明：** Physical Canvas：面向机器人策略评估与学习的视觉触觉世界模型。

## 开源状态

- arXiv 摘要页/评论给出项目页或外链（https://zebinx.github.io/PhysCanvas_HomePage/）；未发现代码仓库链接（2026-10-26，仅核对 arXiv 摘要页）

## 核心摘录

1. **策展来源：** [【10.19-10.23前沿论文动态】Manipulation 37篇](../blogs/wechat_senlanke_weekly_manipulation_2026-10-19_23.md)
2. **周报所述问题：** 仅根据视觉预测操作结果，难以完整表达接触丰富任务中的物理交互。机器人策略评估还需要考虑接触状态及其变化。
3. **周报所述创新点：** Physical Canvas 将视觉与触觉共同用于世界建模，研究通过多模态物理预测支持机器人策略评估和策略学习。
4. **arXiv 摘要（英文节选）：** Evaluating and post-training robot policies through physical interaction is costly and difficult to scale, motivating action-conditioned world models as interactive simulators. However, visually plausible predictions can misrepresent contact dynamics, providing unreliable feedback for policy evaluation and learning. We introduce PhysCanvas, a state-consistent visuo-tactile world model for contact-rich robot manipulation.

**对 wiki 的映射**

- [paper-physical-canvas-vision-tactile-world-model](../../wiki/entities/paper-physical-canvas-vision-tactile-world-model.md)

## 作者全文核对

- **固定全文：** <https://arxiv.org/pdf/2610.28613v1>
- **核对范围：** 34 页作者全文；方法、实验协议、结果与适用边界，表格或补充细节见下。
- **通读：** 已完成

表 4 是三次运行的真机策略成功率，π₀.₅ 四项任务均值由 SFT 59.1% 到 M1 67.5% 与 M4 70.8%，但 Bottle 由 M1 的 90.0% 降为 M4 的 86.6%；两种后训练都用冻结状态奖励。

该 GRPO 比较只含适用流匹配或扩散形式的策略，ACT 未列入后训练。FM 的试管和魔方任务仍为零，不能用均值掩盖。
