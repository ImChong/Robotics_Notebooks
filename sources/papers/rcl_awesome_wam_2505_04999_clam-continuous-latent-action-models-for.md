# CLAM: Continuous Latent Action Models for Robot Learning from Unlabeled Demonstrations

> 来源归档（RCL Awesome World-Action Models · ``docs/PAPERS.md`` / ``data/papers.json``）

- **列表：** [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- **PAPERS.md：** <https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md>
- **分组：** Related resources
- **编号：** 197/564
- **入库日期：** 2026-09-25
- **arXiv：** 2505.04999
- **出处：** IEEE/RSJ International Conference on Intelligent Robots and Systems 2026 (arXiv journal reference)
- **提交日：** 2025-05-08
- **论文：** <https://arxiv.org/abs/2505.04999>
- **代码：** 未在清单中标注

- **子类 / 象限：** Latent-action & representation methods · 不适用
- **Contribution（清单）：** CLAM learns continuous action codes from robot observation transitions, grounds them with limited action-labeled data, then imitates expert videos in that latent space. Deployment uses a policy and action decoder; future-observation prediction serves training. Its strongest evidence concerns action-label scarcity wi...
- **沉淀到 wiki：** [`wiki/entities/paper-rcl-2505-04999-clam-continuous-latent-action-models-for-robot-l.md`](../../wiki/entities/paper-rcl-2505-04999-clam-continuous-latent-action-models-for-robot-l.md)

---

- **核对范围：** 2026-12-07，通读 arXiv:2505.04999v2 正文 §I–VII 与附录 Tables IV–VII。
- **通读：** 已完成

## 开源边界（步骤 2.5）

| 已发布 | 备注 |
|--------|------|
| 清单条目元数据 | 本 source 为策展摘录，非全文转存 |
| 代码/权重 | 以项目页 / GitHub 实际链接为准；清单标注见上 |

## 对 wiki 的映射

- 实体页：[`wiki/entities/paper-rcl-2505-04999-clam-continuous-latent-action-models-for-robot-l.md`](../../wiki/entities/paper-rcl-2505-04999-clam-continuous-latent-action-models-for-robot-l.md)
- 列表实体：[`wiki/entities/paper-rcl-wam-robot-learning-control-survey.md`](../../wiki/entities/paper-rcl-wam-robot-learning-control-survey.md)

## 本批核对

无动作机器人视频用于潜动作学习，少量带动作 play 数据用于联合解码，继而为无标签专家轨迹重标记。实验限定同具身，离散、连续和连续联合解码的 MetaWorld 消融分别为 16%、23%、74%。

- [论文页面](https://arxiv.org/abs/2505.04999v2)
- [论文 PDF](https://arxiv.org/pdf/2505.04999v2)
