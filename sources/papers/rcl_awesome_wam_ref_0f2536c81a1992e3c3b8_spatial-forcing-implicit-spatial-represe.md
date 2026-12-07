# Spatial Forcing: Implicit Spatial Representation Alignment for Vision-Language-Action Model

> 来源归档（RCL Awesome World-Action Models · ``docs/PAPERS.md`` / ``data/papers.json``）

- **通读：** 已完成
- **核对版本：** [作者原文 PDF](https://arxiv.org/pdf/2510.12276v2)（含本版本补充材料与附录，如有）。

- **列表：** [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- **PAPERS.md：** <https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md>
- **分组：** VLA
- **编号：** 254/564
- **入库日期：** 2026-09-25
- **arXiv：** 2510.12276（ICLR 2026 及作者预印本）
- **出处：** ICLR 2026
- **提交日：** —
- **论文：** <https://openreview.net/forum?id=euMVC1DO4k>
- **代码：** 未在清单中标注

- **子类 / 象限：** VLA后训练与数据增强 · 空间感知增强VLA · 不适用
- **Contribution（清单）：** RCL Awesome WAM 清单收录（VLA）；细节以原文 PDF / 项目页为准。
- **沉淀到 wiki：** [`wiki/entities/paper-rcl-ref-0f2536c81a1992e3c3b8-spatial-forcing-implicit-spatial-representation.md`](../../wiki/entities/paper-rcl-ref-0f2536c81a1992e3c3b8-spatial-forcing-implicit-spatial-representation.md)

---

## 开源边界（步骤 2.5）

| 已发布 | 备注 |
|--------|------|
| 清单条目元数据 | 本 source 为策展摘录，非全文转存 |
| 代码/权重 | 以项目页 / GitHub 实际链接为准；清单标注见上 |

## 对 wiki 的映射

- 实体页：[`wiki/entities/paper-rcl-ref-0f2536c81a1992e3c3b8-spatial-forcing-implicit-spatial-representation.md`](../../wiki/entities/paper-rcl-ref-0f2536c81a1992e3c3b8-spatial-forcing-implicit-spatial-representation.md)
- 列表实体：[`wiki/entities/paper-rcl-wam-robot-learning-control-survey.md`](../../wiki/entities/paper-rcl-wam-robot-learning-control-survey.md)

## 原文通读补记（2026-12-07）

- §2：视觉主干中间 token 经投影后，对冻结 VGGT 逐 token 做余弦对齐，训练仍保留动作目标；推理时移除对齐支路，不需要深度传感器。
- §3、表 1：四个 LIBERO 套件分别为 99.4%、99.6%、98.8%、96.0%，按论文口径均值 98.5%；这些是仿真任务成功率。§4 的真机实验使用遥操作示范并按任务微调，不能解读为任意任务零样本部署。
- 附录 A–D：对齐权重 0.5 是报告的默认值；过重会损害动作预测（表 3 的 12.5 对应 81.2%，低于 0.5 的 93.6%）。附录说明 t-SNE 可视化、30 Hz 主从臂数据记录和基线配置。
