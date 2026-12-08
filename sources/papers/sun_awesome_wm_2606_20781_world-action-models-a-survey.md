# World Action Models: A Survey

> 来源归档（sun254667 Awesome 策展索引级）

- **列表：** [Awesome World Models](https://github.com/sun254667/awesome-world-models)
- **分组：** Surveys & Overviews
- **编号：** 542/571
- **入库日期：** 2026-08-10
- **arXiv：** 2606.20781
- **出处：** arXiv 2026
- **论文：** <https://arxiv.org/abs/2606.20781>
- **代码：** 未在清单中标注

- **Highlights（清单）：** First systematic survey of World Action Models (WAMs), clarifying boundaries between world models, video generation models, action-grounded video world models, VLA policies, and WAMs.
- **沉淀到 wiki：** [`wiki/entities/paper-sa-2606-20781-world-action-models-a-survey.md`](../../wiki/entities/paper-sa-2606-20781-world-action-models-a-survey.md)

---

- **核对范围：** 2026-12-07，通读 arXiv:2606.20781v1 正文 §1–8，含 Tables 1–2 的论文普查、部署方式和开放问题。
- **通读：** 已完成

## 开源边界（步骤 2.5）

| 已发布 | 备注 |
|--------|------|
| 清单条目元数据 | 本 source 为策展摘录，非全文转存 |
| 代码/权重 | 以项目页 / GitHub 实际链接为准；清单标注见上 |

## 对 wiki 的映射

- 实体页：[`wiki/entities/paper-sa-2606-20781-world-action-models-a-survey.md`](../../wiki/entities/paper-sa-2606-20781-world-action-models-a-survey.md)
- 列表实体：[`wiki/entities/awesome-world-models.md`](../../wiki/entities/awesome-world-models.md)

## 本批核对

- **机制**　三种设计哲学依先生成渲染结果、只供动作读取的潜表示、或无需视频生成骨干来区分。式 37 独立记录预测表征、骨干、动作耦合和部署节奏，运行方式分开环、分块闭环、单步闭环、交互仿真。
- **评测**　Table 1 将 UniPi 列为像素解码、先预测后取动作、开环，将 LingBot-VA 列为像素可解码 latent、预测后动作头、交互；Table 2 将 FLARE 列为特征教师目标、联合嵌入骨干、分块。
- **适用范围**　分类汇总了论文各自的协议，未重跑横向统一实验。第 7 节强调同一预算下报告成功率、时延、持续预测时长、峰值显存与接触失败类别。

- [论文页面](https://arxiv.org/abs/2606.20781v1)
- [论文 PDF](https://arxiv.org/pdf/2606.20781v1)
