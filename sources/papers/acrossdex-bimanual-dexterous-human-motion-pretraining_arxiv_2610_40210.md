# AcrossDEX 1.0（arXiv:2610.40210）
- **核对范围：** 已提取并核对 arXiv:2610.40210 官方全文（PDF `pdftotext` / arXiv HTML 全文文本）的核心方法、实验设置与局限。
- **通读：** 已完成

> 来源归档（paper）

- **标题：** AcrossDEX 1.0: From Human Motion Pretraining to Bimanual Dexterous Manipulation across Hand Embodiments
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2610.40210>
- **PDF：** <https://arxiv.org/pdf/2610.40210>
- **作者：** Yang, Xiaoyu, Wu, Nan
- **arXiv 评论栏：** （无）

- **入库日期：** 2026-11-02
- **一句话说明：** AcrossDEX 1.0：从人类运动预训练到跨灵巧手本体的双臂操作。

## 开源状态

- arXiv 摘要页与评论未见代码或项目页链接（仅核对 arXiv 摘要页，不代表未发布）（2026-11-02，仅核对 arXiv 摘要页）

## 核心摘录

1. **策展来源：** [【10.26-10.30前沿论文动态】Manipulation 57篇](../blogs/wechat_senlanke_weekly_manipulation_2026-10-26_30.md)
2. **周报所述问题：** 不同灵巧手的手指自由度和动作空间不同，难以直接复用从人类视频学习的双手协调能力。
3. **周报所述创新点：** 将人类双手运动预训练、仿真专家学习和机器人闭环执行连接起来，使用共享手腕表示、独立手指特征和有效性掩码，同时适配 Inspire Hand 和 Allegro Hand。研究还比较直接回归、Diffusion 和 Flow Matching，并分析动作块连续性对双臂协同执行的影响。
4. **arXiv 摘要（英文节选）：** Bimanual dexterous manipulation requires continuous coordination of wrist motion, finger contact, and object motion. Human videos provide rich manipulation experience. Using this experience for robot control requires aligning human poses with robot commands and accounting for embodiment-specific kinematics and contact dynamics.

**对 wiki 的映射**

- [paper-acrossdex-bimanual-dexterous-human-motion-pretraining](../../wiki/entities/paper-acrossdex-bimanual-dexterous-human-motion-pretraining.md)
