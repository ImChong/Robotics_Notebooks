# π_RL: Online RL Fine-tuning for Flow-based Vision-Language-Action Models

> 来源归档（RCL Awesome World-Action Models · ``docs/PAPERS.md`` / ``data/papers.json``）

- **列表：** [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- **PAPERS.md：** <https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md>
- **分组：** VLA
- **编号：** 266/564
- **入库日期：** 2026-09-25
- **arXiv：** 2510.25889
- **出处：** 2025
- **提交日：** 2025-10-29
- **论文：** <https://arxiv.org/abs/2510.25889>
- **代码：** 未在清单中标注

- **子类 / 象限：** VLA后训练与数据增强 · 扩散与流匹配VLA · 不适用
- **Contribution（清单）：** RCL Awesome WAM 清单收录（VLA）；细节以原文 PDF / 项目页为准。
- **沉淀到 wiki：** [`wiki/entities/paper-rcl-2510-25889-rl-online-rl-fine-tuning-for-flow-based-vision-l.md`](../../wiki/entities/paper-rcl-2510-25889-rl-online-rl-fine-tuning-for-flow-based-vision-l.md)

---

- **核对范围：** 2026-12-08，通读 arXiv:2510.25889v3 正文及附录 A–J，含分布内外协议、Tables 3–13、GR00T 与限制。
- **通读：** 已完成

## 开源边界（步骤 2.5）

| 已发布 | 备注 |
|--------|------|
| 清单条目元数据 | 本 source 为策展摘录，非全文转存 |
| 代码/权重 | 以项目页 / GitHub 实际链接为准；清单标注见上 |

## 对 wiki 的映射

- 实体页：[`wiki/entities/paper-rcl-2510-25889-rl-online-rl-fine-tuning-for-flow-based-vision-l.md`](../../wiki/entities/paper-rcl-2510-25889-rl-online-rl-fine-tuning-for-flow-based-vision-l.md)
- 列表实体：[`wiki/entities/paper-rcl-wam-robot-learning-control-survey.md`](../../wiki/entities/paper-rcl-wam-robot-learning-control-survey.md)

## 本批核对

- **机制**　先用示范监督微调，再冻结 VLM 并在环境交互中更新动作专家。Flow-SDE 将一步改为随机转移，Flow-Noise 学习噪声条件；两种路径都给 PPO 计算概率比的接口。
- **评测**　LIBERO 中 π0.5 从少样本 SFT 的 77.1% 到 Flow-Noise 的 98.3%。CALVIN scene D 的 π0.5 Flow-SDE 五连任务为 87.0%，与 ABC→D 的 79.1% 分属不同协议。GR00T N1.5 用 Flow-SDE 从 52.5% 升到 89.9%。
- **适用范围**　新任务类别的 MetaWorld ML45 未见稳定泛化改善，ManiSkill 语义 OOD 也较难。附录 C.1 最后一段称单条示范，和同节方法列出的 40 条 π0.5 示范不一致。

- [论文页面](https://arxiv.org/abs/2510.25889v3)
- [论文 PDF](https://arxiv.org/pdf/2510.25889v3)
