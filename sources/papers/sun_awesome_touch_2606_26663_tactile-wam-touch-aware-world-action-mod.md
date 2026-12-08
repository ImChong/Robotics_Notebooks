# Tactile-WAM: Touch-Aware World Action Model with Tactile Asymmetric Attention

> 来源归档（sun254667 Awesome 策展索引级）

- **列表：** [Awesome Touch](https://github.com/sun254667/awesome-touch)
- **分组：** Tactile World Action Models WAM
- **编号：** 056/065
- **入库日期：** 2026-08-10
- **arXiv：** 2606.26663
- **出处：** arXiv 2026
- **论文：** <https://arxiv.org/abs/2606.26663>
- **代码：** 未在清单中标注

- **Highlights（清单）：** Introduces Tactile Asymmetric Attention Mechanism (TAAM) with VideoClean mask to prevent tactile pollution; improves mean success rate by 38.9% overall and 86% on contact-rich tasks.
- **沉淀到 wiki：** [`wiki/entities/paper-sa-2606-26663-tactile-wam-touch-aware-world-action-model-with.md`](../../wiki/entities/paper-sa-2606-26663-tactile-wam-touch-aware-world-action-model-with.md)

---

- **核对范围：** 2026-12-07，通读 arXiv:2606.26663v3 正文 §1–6、随文附录 A–C，含 Tables 1–6 与 Fig. S1–S24。
- **通读：** 已完成

## 开源边界（步骤 2.5）

| 已发布 | 备注 |
|--------|------|
| 清单条目元数据 | 本 source 为策展摘录，非全文转存 |
| 代码/权重 | 以项目页 / GitHub 实际链接为准；清单标注见上 |

## 对 wiki 的映射

- 实体页：[`wiki/entities/paper-sa-2606-26663-tactile-wam-touch-aware-world-action-model-with.md`](../../wiki/entities/paper-sa-2606-26663-tactile-wam-touch-aware-world-action-model-with.md)
- 列表实体：[`wiki/entities/awesome-touch.md`](../../wiki/entities/awesome-touch.md)

## 本批核对

- **机制**　同一冻结 Wan VAE 分别编码 RGB 和拼接后的双侧触觉。VideoClean 单向阻止视觉查询读取触觉键，动作仍可读取；用已观测两帧的六维形变代理给动作到触觉的块内注意力加偏置，并在训练时监督未来八次相邻帧转变。
- **评测**　ManiFeel 由 DreamZero 的 70/450 提升到 147/450，仍低于预训练 π0.5 的 165/450。真机五项任务、六种条件共成功 59/120。20K 检查点预测与 DreamZero 的 MSE 下降 21.8%，对真值质量的配对置信区间包含零。
- **适用范围**　触觉代理监督与注意力偏置一起加入，未分离两者贡献。附录 B 的接口宽度为八，ManiFeel 评测协议描述七维接口，复现需核实配置；电话取放是附图示例，不计入六种条件的量化统计。

- [论文页面](https://arxiv.org/abs/2606.26663v3)
- [论文 PDF](https://arxiv.org/pdf/2606.26663v3)
