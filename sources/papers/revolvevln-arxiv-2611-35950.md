# RevolveVLN: Evolving Egocentric Memory towards Spatial Intelligence in Vision-Language Navigation

- **作者：** Yilin Jia、Yangyi Zhong、Hongze Yao、Mai Liu、Xiaohui Lv、Shuai Tao、Wulong Liu、Rong Li、Zeying Gong、Tianshuai Hu、Junfeng Fan、Junwei Liang。
- **机构：** 中国科学院自动化研究所、香港科技大学（广州）、贝塔无限（Beta Infinity）、香港科技大学。
- **原文：** [arXiv:2611.35950v1](https://arxiv.org/abs/2611.35950v1) · [HTML 全文](https://arxiv.org/html/2611.35950v1) · [PDF](https://arxiv.org/pdf/2611.35950v1)。v1 提交于 2026-11-26。
- **项目主页：** [作者项目页](https://yilinj10.github.io/RevolveVLN/) · [贝塔无限项目页](https://betainfinityai.github.io/RevolveVLN/)。
- **代码与模型页：** [YilinJ10/RevolveVLN](https://github.com/YilinJ10/RevolveVLN) · [Hugging Face](https://huggingface.co/yilin-jia/RevolveVLN)，截至核对日未发布策略实现或权重。
- **查阅日期：** 2026-12-08。
- **核对范围：** v1 正文 §1–5 与附录 A–D，含方法、训练/推理差异、表 1–4、补充消融、可视化和实机失败例。
- **通读：** 已完成

| 证据 | 核对结论 |
|---|---|
| §3、附录 A | 单目 RGB；R³ 按新帧维护状态；刷新历史内容、增强当前视图、用显式相对几何重组注意力。 |
| 表 1 | 仅基准训练的 R2R-CE/RxR-CE SR 为 64.2/65.3%；加 110 万样本后为 69.3/70.0%，不代表所有指标超过大规模基线。 |
| 表 2 与附录 B | NavSpace 的零样本平均 SR 为 29.1/33.7%；精确移动分项仍落后 GPT-6.1-sol (high)。 |
| 表 3–4、附录 B–C | Reinforce 移除影响最大；身份变换对照隔离显式 3D 作用。附录的读出头与基于真实深度的可视化不是导航输入。 |
| §4.5、附录 D | 轮式平台六项室内展示；远端单 RTX 5090 D v2 推理，本地 Nav2 跟踪由里程计对齐的轨迹；报告精确距离/角度指令失败例。 |

对应：[RevolveVLN 知识详情](../../wiki/entities/paper-revolvevln.md)。
