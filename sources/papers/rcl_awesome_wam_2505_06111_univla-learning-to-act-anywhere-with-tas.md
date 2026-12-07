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

- **核对范围：** 2026-12-07，核对 §III 的潜动作、解码设计与 §IV–VI 对比、局限；附录消融和各任务详情尚未逐项读完。
- **通读：** 未完成

## 开源边界（步骤 2.5）

| 已发布 | 备注 |
|--------|------|
| 清单条目元数据 | 本 source 为策展摘录，非全文转存 |
| 代码/权重 | 以项目页 / GitHub 实际链接为准；清单标注见上 |

## 对 wiki 的映射

- 实体页：[`wiki/entities/paper-rcl-2505-06111-univla-learning-to-act-anywhere-with-task-centri.md`](../../wiki/entities/paper-rcl-2505-06111-univla-learning-to-act-anywhere-with-task-centri.md)
- 列表实体：[`wiki/entities/paper-rcl-wam-robot-learning-control-survey.md`](../../wiki/entities/paper-rcl-wam-robot-learning-control-survey.md)

## 本批核对

OpenDriveLab 论文通过任务条件离散潜动作连接异构视频与下游动作，固定 codebook 粒度和主要以单臂为主的实验是文中限制。

- [论文页面](https://arxiv.org/abs/2505.06111v3)
- [论文 PDF](https://arxiv.org/pdf/2505.06111v3)
