# Latent-WAM: Latent World Action Modeling for End-to-End Autonomous Driving

> 来源归档（sun254667 Awesome 策展索引级）

- **列表：** [Awesome World Models](https://github.com/sun254667/awesome-world-models)
- **分组：** 82 Autonomous Driving
- **编号：** 452/571
- **入库日期：** 2026-08-10
- **arXiv：** 2603.24581
- **出处：** arXiv 2026
- **论文：** <https://arxiv.org/abs/2603.24581>
- **代码：** 未在清单中标注

- **Highlights（清单）：** Latent world action modeling for trajectory planning via spatial-aware and dynamic-aware latent representations.
- **沉淀到 wiki：** [`wiki/entities/paper-sa-2603-24581-latent-wam-latent-world-action-modeling-for-end.md`](../../wiki/entities/paper-sa-2603-24581-latent-wam-latent-world-action-modeling-for-end.md)

---

- **核对范围：** 2026-12-07，通读 arXiv:2603.24581v2（ACM MM 2026）正文 §1–5 与补充材料 A–D，含 Tables 1–7。
- **通读：** 已完成

## 开源边界（步骤 2.5）

| 已发布 | 备注 |
|--------|------|
| 清单条目元数据 | 本 source 为策展摘录，非全文转存 |
| 代码/权重 | 以项目页 / GitHub 实际链接为准；清单标注见上 |

## 对 wiki 的映射

- 实体页：[`wiki/entities/paper-sa-2603-24581-latent-wam-latent-world-action-modeling-for-end.md`](../../wiki/entities/paper-sa-2603-24581-latent-wam-latent-world-action-modeling-for-end.md)
- 列表实体：[`wiki/entities/awesome-world-models.md`](../../wiki/entities/awesome-world-models.md)

## 本批核对

- **机制**　用冻结 WorldMirror 的几何特征蒸馏相机编码器，压缩为场景 token。训练时 DLWM 自回归预测潜状态，部署只保留场景编码与轨迹解码，不执行未来预测分支。
- **评测**　NAVSIM v2 为 89.3 EPDMS，零样本 HUGSIM 为 45.9 RC 和 28.9 HD-Score。完整模型 104M，在 A100 单样本三次预热后十次前向平均 107 ms。
- **适用范围**　几何特征直接拼接为 88.0，蒸馏为 89.3。HUGSIM 的 HD-Score 含路线完成度，和 NAVSIM v2 EPDMS 的子项与聚合方式不同；均是基准结果。

- [论文页面](https://arxiv.org/abs/2603.24581v2)
- [论文 PDF](https://arxiv.org/pdf/2603.24581v2)
