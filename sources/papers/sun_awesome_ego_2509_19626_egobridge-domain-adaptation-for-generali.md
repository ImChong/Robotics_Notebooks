# EgoBridge: Domain Adaptation for Generalizable Imitation from Egocentric Human Videos

> 来源归档（sun254667 Awesome 策展索引级）

- **列表：** [Awesome Egocentric Vision](https://github.com/sun254667/awesome-egocentric-vision)
- **分组：** 27 Embodied AI & Vision-Language-Action Ego-VLA
- **编号：** 078/249
- **入库日期：** 2026-08-10
- **arXiv：** 2509.19626
- **出处：** NeurIPS 2025
- **论文：** <https://arxiv.org/abs/2509.19626>
- **代码：** 未在清单中标注

- **Highlights（清单）：** Optimal transport alignment between human visual-action distributions, improving imitation success rate by 44% over standard baselines
- **沉淀到 wiki：** [`wiki/entities/paper-sa-2509-19626-egobridge-domain-adaptation-for-generalizable-im.md`](../../wiki/entities/paper-sa-2509-19626-egobridge-domain-adaptation-for-generalizable-im.md)

---

- **核对范围：** 2026-12-07，通读 arXiv:2509.19626v1 正文 §1–6、附录 A–J，含 Algorithm 1、采集坐标和 100 种子仿真。
- **通读：** 已完成

## 开源边界（步骤 2.5）

| 已发布 | 备注 |
|--------|------|
| 清单条目元数据 | 本 source 为策展摘录，非全文转存 |
| 代码/权重 | 以项目页 / GitHub 实际链接为准；清单标注见上 |

## 对 wiki 的映射

- 实体页：[`wiki/entities/paper-sa-2509-19626-egobridge-domain-adaptation-for-generalizable-im.md`](../../wiki/entities/paper-sa-2509-19626-egobridge-domain-adaptation-for-generalizable-im.md)
- 列表实体：[`wiki/entities/awesome-egocentric-vision.md`](../../wiki/entities/awesome-egocentric-vision.md)

## 本批核对

- **机制**　将 DTW 近邻伪配对用于折扣潜距离代价，在 Sinkhorn 输运上对齐人和机器人的联合行为特征，并保留各域行为克隆监督。人的未来手位姿统一映射到当前眼镜坐标。
- **评测**　按 Table 2，抽屉域内 MSE 伪配对 14%，DTW 联合 OT 为 47%；未见行为为 17% 与 33%。PushT 在背景变化并镜像时 EgoBridge 39%，普通 OT 8%。
- **适用范围**　正文把抽屉域内替代值写成 17%，与表冲突。真机两域动作块都含 100 点，但人约 0.9 秒、机器人 2 秒，不能按等时长逐帧配对。

- [论文页面](https://arxiv.org/abs/2509.19626v1)
- [论文 PDF](https://arxiv.org/pdf/2509.19626v1)
