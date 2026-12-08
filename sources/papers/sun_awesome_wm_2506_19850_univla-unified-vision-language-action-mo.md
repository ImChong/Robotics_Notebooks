# UniVLA: Unified Vision-Language-Action Model

> 来源归档（sun254667 Awesome 策展索引级）

- **列表：** [Awesome World Models](https://github.com/sun254667/awesome-world-models)
- **分组：** 62 Joint WAM & Unified VLA-World Models
- **编号：** 209/571
- **入库日期：** 2026-08-10
- **arXiv：** 2506.19850
- **出处：** arXiv 2025
- **论文：** <https://arxiv.org/abs/2506.19850>
- **代码：** <https://robertwyq.github.io/univla.github>

- **Highlights（清单）：** Unified vision-language-action model.
- **沉淀到 wiki：** [`wiki/entities/paper-sa-2506-19850-univla-unified-vision-language-action-model.md`](../../wiki/entities/paper-sa-2506-19850-univla-unified-vision-language-action-model.md)

---

- **核对范围：** 2026-12-07，通读 arXiv:2506.19850v1 正文 §1–5、附录 A–C，含 Table 4–8 的预训练、消融、ALOHA 和 NAVSIM 配置。
- **通读：** 已完成

## 开源边界（步骤 2.5）

| 已发布 | 备注 |
|--------|------|
| 清单条目元数据 | 本 source 为策展摘录，非全文转存 |
| 代码/权重 | 以项目页 / GitHub 实际链接为准；清单标注见上 |

## 对 wiki 的映射

- 实体页：[`wiki/entities/paper-sa-2506-19850-univla-unified-vision-language-action-model.md`](../../wiki/entities/paper-sa-2506-19850-univla-unified-vision-language-action-model.md)
- 列表实体：[`wiki/entities/awesome-world-models.md`](../../wiki/entities/awesome-world-models.md)

## 本批核对

- **机制**　BAAI 的 UniVLA 用 VQ 编码图像、FAST/DCT 编码连续动作，在共享词表内交错排列。世界模型阶段只监督视觉，策略微调阶段只监督动作。
- **评测**　主实验 LIBERO 平均 95.5%，Long 为 94.0%。Table 4 在统一数据口径下，动作预测后训练使 LIBERO 从 48.5% 降至 43.9%，语言条件视频世界模型则升至 94.2%。NAVSIM 仅前视输入得到 81.7 PDMS。
- **适用范围**　主文和附录给出不同的后训练步数描述，复现需明确所对应的配置。ALOHA 附录给出采集与数据处理，不能将仿真成功率当作真机指标。

- [论文页面](https://arxiv.org/abs/2506.19850v1)
- [论文 PDF](https://arxiv.org/pdf/2506.19850v1)
