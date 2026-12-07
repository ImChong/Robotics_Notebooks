# VT-Refine: Learning Bimanual Assembly with Visuo-Tactile Feedback via Simulation Fine-Tuning

> 来源归档（sun254667 Awesome 策展索引级）

- **列表：** [Awesome Touch](https://github.com/sun254667/awesome-touch)
- **分组：** 53 Diffusion Policies for Tactile Manipulation
- **编号：** 035/065
- **入库日期：** 2026-08-10
- **arXiv：** 2510.14930
- **出处：** CoRL 2025
- **论文：** <https://arxiv.org/abs/2510.14930>
- **代码：** 未在清单中标注

- **Highlights（清单）：** Combines real-world demonstrations, high-fidelity tactile simulation, and RL for precise bimanual assembly; diffusion policy trained on small demonstrations then refined via large-scale RL in simulated digital twin.
- **沉淀到 wiki：** [`wiki/entities/paper-sa-2510-14930-vt-refine-learning-bimanual-assembly-with-visuo.md`](../../wiki/entities/paper-sa-2510-14930-vt-refine-learning-bimanual-assembly-with-visuo.md)

---

- **核对范围：** 2026-12-07，通读 arXiv:2510.14930v2 正文 §1–7 与附录 A–D。
- **通读：** 已完成

## 开源边界（步骤 2.5）

| 已发布 | 备注 |
|--------|------|
| 清单条目元数据 | 本 source 为策展摘录，非全文转存 |
| 代码/权重 | 以项目页 / GitHub 实际链接为准；清单标注见上 |

## 对 wiki 的映射

- 实体页：[`wiki/entities/paper-sa-2510-14930-vt-refine-learning-bimanual-assembly-with-visuo.md`](../../wiki/entities/paper-sa-2510-14930-vt-refine-learning-bimanual-assembly-with-visuo.md)
- 列表实体：[`wiki/entities/awesome-touch.md`](../../wiki/entities/awesome-touch.md)

## 本批核对

FlexiTac 的 12 × 32 阵列经 Kelvin–Voigt 法向接触标定，触点投到相机框架后与深度点云融合。30 个示范用于预训练；仿真微调用 DPPO，最终回到真机评价。剪切测量、可变形对象和手工标定仍有限制。

- [论文页面](https://arxiv.org/abs/2510.14930v2)
- [论文 PDF](https://arxiv.org/pdf/2510.14930v2)
