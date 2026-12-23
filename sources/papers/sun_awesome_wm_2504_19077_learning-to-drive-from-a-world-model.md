# Learning to Drive from a World Model
- **核对范围：** 历史 PDF 通读；2026-12-23 再通读 [arXiv v1 HTML](https://arxiv.org/html/2504.19077v1) 正文 §1–6、全部图表说明、实验表及参考文献（无独立附录），并通读 [作者配套博客](https://blog.comma.ai/mlsim/) 全文。
- **通读：** 已完成

> 来源归档（保留策展坐标，补充论文全文核查）

- **列表：** [Awesome World Models](https://github.com/sun254667/awesome-world-models)
- **分组：** 82 Autonomous Driving
- **编号：** 454/571
- **入库日期：** 2026-08-10
- **arXiv：** 2504.19077
- **出处：** arXiv 2025
- **论文：** <https://arxiv.org/abs/2504.19077>
- **代码：** 未在清单中标注

- **Highlights（清单）：** Learning to drive from a world model.
- **沉淀到 wiki：** [`wiki/entities/paper-sa-2504-19077-learning-to-drive-from-a-world-model.md`](../../wiki/entities/paper-sa-2504-19077-learning-to-drive-from-a-world-model.md)

---

## 论文核对要点

- 未来锚定世界模型训练模拟器与参考计划头；策略读历史，利用自己闭环访问的状态进行参考动作监督。默认 500M、400k 片段、5 Hz、15 步采样。
- 表 2：开环 MAE off-policy 0.361 / 世界模型 0.394；MetaDrive 中心收敛 5/24 对 24/24、换道 8/20 对 19/20。开环误差不代替闭环评价。
- 表 3：约 500 用户两个月，世界模型 40,026 行程、开启时长 29.92%、距离 52.49%（重投影 47,047、27.63%、48.10%）；当时实车端到端只用于横向，非 1.0 学习纵向。
- 原始论文未发现独立全套可执行训练仓；后续 1.0 模型包/示例分开见 [1.0 官方资料](../blogs/openpilot_1_0_model_card_release_2026-12-15.md)。

## 开源边界（步骤 2.5）

| 已发布 | 备注 |
|--------|------|
| 清单条目元数据 | 本 source 为策展摘录，非全文转存 |
| 代码/权重 | 以项目页 / GitHub 实际链接为准；清单标注见上 |

## 对 wiki 的映射

- 实体页：[`wiki/entities/paper-sa-2504-19077-learning-to-drive-from-a-world-model.md`](../../wiki/entities/paper-sa-2504-19077-learning-to-drive-from-a-world-model.md)
- 列表实体：[`wiki/entities/awesome-world-models.md`](../../wiki/entities/awesome-world-models.md)
