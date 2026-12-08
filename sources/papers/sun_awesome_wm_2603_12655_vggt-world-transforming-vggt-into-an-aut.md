# VGGT-World: Transforming VGGT into an Autoregressive Geometry World Model

> 来源归档（sun254667 Awesome 策展索引级）

- **列表：** [Awesome World Models](https://github.com/sun254667/awesome-world-models)
- **分组：** 43 3D & 4D World Models General Purpose
- **编号：** 105/571
- **入库日期：** 2026-08-10
- **arXiv：** 2603.12655
- **出处：** arXiv 2026
- **论文：** <https://arxiv.org/abs/2603.12655>
- **代码：** 未在清单中标注

- **Highlights（清单）：** Bypasses video generation to predict temporal evolution of frozen geometry foundation model features.
- **沉淀到 wiki：** [`wiki/entities/paper-sa-2603-12655-vggt-world-transforming-vggt-into-an-autoregress.md`](../../wiki/entities/paper-sa-2603-12655-vggt-world-transforming-vggt-into-an-autoregress.md)

---

- **核对范围：** 2026-12-07，通读 arXiv:2603.12655v1 正文及补充材料 A–D，含 sequential ELBO 推导、时序拆分与几何补测。
- **通读：** 已完成

## 开源边界（步骤 2.5）

| 已发布 | 备注 |
|--------|------|
| 清单条目元数据 | 本 source 为策展摘录，非全文转存 |
| 代码/权重 | 以项目页 / GitHub 实际链接为准；清单标注见上 |

## 对 wiki 的映射

- 实体页：[`wiki/entities/paper-sa-2603-12655-vggt-world-transforming-vggt-into-an-autoregress.md`](../../wiki/entities/paper-sa-2603-12655-vggt-world-transforming-vggt-into-an-autoregress.md)
- 列表实体：[`wiki/entities/awesome-world-models.md`](../../wiki/entities/awesome-world-models.md)

## 本批核对

- **机制**　VGGT 的前五层聚合器抽几何 latent，余层及几何头解码。初训两帧预测两帧，第二阶段把部分积分轨迹和真值混合作后续块条件，梯度只经过后一轮，推理以步长一滑窗。
- **评测**　Cityscapes 深度 short/mid 的对应时距是 187.5/562.5 ms，KITTI 是 200/600 ms。附录估计位姿的 ATE 在 KITTI 和 TartanAir 为 0.4157 m 和 0.1464 m。
- **适用范围**　所谓 upper bound 是将未来真图送入 VGGT 的上界基线。当前未验证以显式动作条件控制未来，异构大规模数据的长程泛化也未建立。

- [论文页面](https://arxiv.org/abs/2603.12655v1)
- [论文 PDF](https://arxiv.org/pdf/2603.12655v1)
