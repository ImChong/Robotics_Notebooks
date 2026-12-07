# PIN-WM: Learning Physics-Informed World Models for Non-Prehensile Manipulation

> 来源归档（sun254667 Awesome 策展索引级）

- **列表：** [Awesome World Models](https://github.com/sun254667/awesome-world-models)
- **分组：** 112 Differentiable Physics Engines & Neural Simulators
- **编号：** 028/571
- **入库日期：** 2026-08-10
- **arXiv：** 2504.16693
- **出处：** arXiv 2025
- **论文：** <https://arxiv.org/abs/2504.16693>
- **代码：** 未在清单中标注

- **Highlights（清单）：** Employs differentiable physics simulation to end‑to‑end identify 3D rigid‑body dynamics systems from a small number of visual interaction trajectories.
- **沉淀到 wiki：** [`wiki/entities/paper-sa-2504-16693-pin-wm-learning-physics-informed-world-models-fo.md`](../../wiki/entities/paper-sa-2504-16693-pin-wm-learning-physics-informed-world-models-fo.md)

---

- **核对范围：** 2026-12-07，通读 arXiv:2504.16693v2 正文 §I–V 与附录的基线、几何扰动和真机扩展实验。
- **通读：** 已完成

## 开源边界（步骤 2.5）

| 已发布 | 备注 |
|--------|------|
| 清单条目元数据 | 本 source 为策展摘录，非全文转存 |
| 代码/权重 | 以项目页 / GitHub 实际链接为准；清单标注见上 |

## 对 wiki 的映射

- 实体页：[`wiki/entities/paper-sa-2504-16693-pin-wm-learning-physics-informed-world-models-fo.md`](../../wiki/entities/paper-sa-2504-16693-pin-wm-learning-physics-informed-world-models-fo.md)
- 列表实体：[`wiki/entities/awesome-world-models.md`](../../wiki/entities/awesome-world-models.md)

## 本批核对

先用 2D Gaussian Splatting 对齐外观，再冻结渲染参数，通过带关节、接触与摩擦约束的可微刚体模型辨识参数。Table III 中引入数字近邻后，真机推移和翻转成功率分别由 65%、60% 变为 75%、65%。已知几何和光照对齐是主要前提。

- [论文页面](https://arxiv.org/abs/2504.16693v2)
- [论文 PDF](https://arxiv.org/pdf/2504.16693v2)
