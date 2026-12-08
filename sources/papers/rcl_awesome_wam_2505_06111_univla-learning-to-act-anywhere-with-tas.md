# UniVLA: Learning to Act Anywhere with Task-centric Latent Actions

> 来源归档（RCL Awesome World-Action Models · ``docs/PAPERS.md`` / ``data/papers.json``）

- **列表：** [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- **PAPERS.md：** <https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md>
- **分组：** VLA
- **编号：** 257/564
- **入库日期：** 2026-09-25
- **arXiv：** 2505.06111
- **出处：** RSS 2025 (arXiv author comments)
- **提交日：** 2025-05-09
- **论文：** <https://arxiv.org/abs/2505.06111>
- **代码：** 未在清单中标注

- **子类 / 象限：** 潜动作预训练 · 自回归VLA
- **Contribution（清单）：** UniVLA learns a discrete action vocabulary from language-annotated videos, teaches a vision-language policy to predict that vocabulary, and adapts a visual-conditioned head to physical controls. Its distinguishing idea is to separate task-relevant motion from distracting changes before policy pretraining. Strong man...
- **沉淀到 wiki：** [`wiki/entities/paper-rcl-2505-06111-univla-learning-to-act-anywhere-with-task-centri.md`](../../wiki/entities/paper-rcl-2505-06111-univla-learning-to-act-anywhere-with-task-centri.md)

---

- **核对范围：** 2026-12-07，通读 arXiv:2505.06111v3（OpenDriveLab UniVLA）原文 §I–VI、附录 A–C，含 Tables A-I–VI 的训练混合、CALVIN、SimplerEnv 与真机。
- **通读：** 已完成

## 开源边界（步骤 2.5）

| 已发布 | 备注 |
|--------|------|
| 清单条目元数据 | 本 source 为策展摘录，非全文转存 |
| 代码/权重 | 以项目页 / GitHub 实际链接为准；清单标注见上 |

## 对 wiki 的映射

- 实体页：[`wiki/entities/paper-rcl-2505-06111-univla-learning-to-act-anywhere-with-task-centri.md`](../../wiki/entities/paper-rcl-2505-06111-univla-learning-to-act-anywhere-with-task-centri.md)
- 列表实体：[`wiki/entities/paper-rcl-wam-robot-learning-control-survey.md`](../../wiki/entities/paper-rcl-wam-robot-learning-control-survey.md)

## 本批核对

- **机制**　从相邻观测和任务条件学习离散潜动作，再用无动作标注的机器人与人类视频预训练通用策略；后训练将潜动作与视觉嵌入通过注意力池化映射为动作块，真机解码器额外用本体状态。
- **评测**　CALVIN ABC→D 平均连续完成 3.80 项，五项全完成 56.5%。SimplerEnv 仅训练解码器为 35.4%，完整微调按 Table A-III 为 47.9%。真机四任务完整预训练版平均 81.7%。
- **适用范围**　SimplerEnv 正文段落给完整微调 42.7%，与附录表的 47.9% 冲突，记录表值并保留差异。预训练包含 BridgeData，不能把此拆分解读为对其布局的零样本检验。

- [论文页面](https://arxiv.org/abs/2505.06111v3)
- [论文 PDF](https://arxiv.org/pdf/2505.06111v3)
