# Fine-Tuning Vision-Language-Action Models: Optimizing Speed and Success

> 来源归档（RCL Awesome World-Action Models · ``docs/PAPERS.md`` / ``data/papers.json``）

- **列表：** [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- **PAPERS.md：** <https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md>
- **分组：** VLA
- **编号：** 233/564
- **入库日期：** 2026-09-25
- **arXiv：** 2502.19645
- **出处：** 2025
- **提交日：** 2025-02-27
- **论文：** <https://arxiv.org/abs/2502.19645>
- **代码：** <https://github.com/moojink/openvla-oft>
- **项目页：** <https://openvla-oft.github.io/>
- **子类 / 象限：** VLA后训练与数据增强 · 不适用
- **Contribution（清单）：** RCL Awesome WAM 清单收录（VLA）；细节以原文 PDF / 项目页为准。
- **沉淀到 wiki：** [`wiki/entities/paper-rcl-2502-19645-fine-tuning-vision-language-action-models-optimi.md`](../../wiki/entities/paper-rcl-2502-19645-fine-tuning-vision-language-action-models-optimi.md)

---

- **核对范围：** 2026-12-07，通读 arXiv:2502.19645v2 正文及附录 A–G，含 Tables I–XVI、FiLM、真机初始化及分项评分。
- **通读：** 已完成

## 开源边界（步骤 2.5）

| 已发布 | 备注 |
|--------|------|
| 清单条目元数据 | 本 source 为策展摘录，非全文转存 |
| 代码/权重 | 以项目页 / GitHub 实际链接为准；清单标注见上 |

## 对 wiki 的映射

- 实体页：[`wiki/entities/paper-rcl-2502-19645-fine-tuning-vision-language-action-models-optimi.md`](../../wiki/entities/paper-rcl-2502-19645-fine-tuning-vision-language-action-models-optimi.md)
- 列表实体：[`wiki/entities/paper-rcl-wam-robot-learning-control-survey.md`](../../wiki/entities/paper-rcl-wam-robot-learning-control-survey.md)

## 本批核对

- **机制**　用带位置编码的空动作嵌入和双向注意力并行解码，以 L1 训练四层连续动作头。LIBERO 每块八步，ALOHA 每块 25 步并在两个视觉骨干中用语言嵌入做逐层 FiLM。
- **评测**　LIBERO 单套独立策略平均 97.1%，四套合训 96.8%，合训加 FiLM 为 97.0%。ALOHA 舀取任务的阶段得分从无 FiLM 的 35.00 升到 100.00。BridgeData V2 子集的平均分为 69.2 对 65.8。
- **适用范围**　真机阶段均分与 LIBERO 二值成功率采用不同口径。BridgeData V2 在 OpenVLA 预训练中出现过，且真机复测选的是原评测任务子集。

- [论文页面](https://arxiv.org/abs/2502.19645v2)
- [论文 PDF](https://arxiv.org/pdf/2502.19645v2)
