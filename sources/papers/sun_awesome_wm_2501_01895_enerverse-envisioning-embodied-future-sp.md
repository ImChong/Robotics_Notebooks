# EnerVerse: Envisioning Embodied Future Space for Robotics Manipulation

> 来源归档（sun254667 Awesome 策展索引级）

- **列表：** [Awesome World Models](https://github.com/sun254667/awesome-world-models)
- **分组：** 812 Manipulation
- **编号：** 292/571
- **入库日期：** 2026-08-10
- **arXiv：** 2501.01895
- **出处：** arXiv 2025
- **论文：** <https://arxiv.org/abs/2501.01895>
- **代码：** 未在清单中标注
- **项目页：** <https://sites.google.com/view/enerverse>
- **Highlights（清单）：** Envisions embodied future space for robotics manipulation.
- **沉淀到 wiki：** [`wiki/entities/paper-sa-2501-01895-enerverse-envisioning-embodied-future-space-for.md`](../../wiki/entities/paper-sa-2501-01895-enerverse-envisioning-embodied-future-space-for.md)

---

- **核对范围：** 2026-12-07，通读 arXiv:2501.01895v3 正文与附录 A–I，含真机、OOD、训练规模和生成数据消融。
- **通读：** 已完成

## 开源边界（步骤 2.5）

| 已发布 | 备注 |
|--------|------|
| 清单条目元数据 | 本 source 为策展摘录，非全文转存 |
| 代码/权重 | 以项目页 / GitHub 实际链接为准；清单标注见上 |

## 对 wiki 的映射

- 实体页：[`wiki/entities/paper-sa-2501-01895-enerverse-envisioning-embodied-future-space-for.md`](../../wiki/entities/paper-sa-2501-01895-enerverse-envisioning-embodied-future-space-for.md)
- 列表实体：[`wiki/entities/awesome-world-models.md`](../../wiki/entities/awesome-world-models.md)

## 本批核对

- **机制**　EnerVerse 以分块视频预测和稀疏记忆组织时序，多视角分支按相机光线编码配合 4DGS 生成数据，策略头在 U-Net 中间特征上预测七维增量动作。
- **评测**　LIBERO-Object 先适配视频生成再训练策略为 93.2%，省略该适配为 85.0%。真机格位放置乘积得分为 0.67；动作单视角约 300 ms/块，单视角视频生成约 20 s/块。
- **适用范围**　附录 G 正文写策略头 18 个 DiT 块，Fig. 12 标 14 块。真机最远两格抓取与放置分数均为一，但位置指令分数为零，需保留分项区别。

- [论文页面](https://arxiv.org/abs/2501.01895v3)
- [论文 PDF](https://arxiv.org/pdf/2501.01895v3)
