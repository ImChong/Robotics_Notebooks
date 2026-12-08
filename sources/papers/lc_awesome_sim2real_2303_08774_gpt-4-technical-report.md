# Gpt-4 technical report

> 来源归档（LongchaoDa AwesomeSim2Real 策展索引级）

- **列表：** [AwesomeSim2Real](https://github.com/LongchaoDa/AwesomeSim2Real)
- **分组：** Observation / Foundation Models
- **编号：** 053/139
- **入库日期：** 2026-09-18
- **arXiv：** 2303.08774
- **出处：** 见清单
- **论文：** <https://arxiv.org/abs/2303.08774>
- **代码：** 未在清单中标注
- **Highlights（清单）：** LongchaoDa AwesomeSim2Real 收录；分组 Observation / Foundation Models。 本页为策展索引级节点，细节以原文为准。
- **沉淀到 wiki：** [`wiki/entities/paper-as-2303-08774-gpt-4-technical-report.md`](../../wiki/entities/paper-as-2303-08774-gpt-4-technical-report.md)

---

- **核对范围：** 2026-12-08，通读 arXiv:2303.08774v6 技术报告正文 §1–7、附录 A–H，以及随文 System Card 的评估、部署缓解及评分规约。
- **通读：** 已完成

## 开源边界（步骤 2.5）

| 已发布 | 备注 |
|--------|------|
| 清单条目元数据 | 本 source 为策展摘录，非全文转存 |
| 代码/权重 | 以项目页 / GitHub 实际链接为准；清单标注见上 |

## 对 wiki 的映射

- 实体页：[`wiki/entities/paper-as-2303-08774-gpt-4-technical-report.md`](../../wiki/entities/paper-as-2303-08774-gpt-4-technical-report.md)
- 列表实体：[`wiki/entities/awesome-sim2real.md`](../../wiki/entities/awesome-sim2real.md)

## 本批核对

- **机制**　报告用更小规模训练拟合含不可约项的损失幂律，并在 HumanEval 的一个子集检验能力外推。System Card 区分早期与发布版本，分别描述专家测试、自动评估、基于规则的奖励模型与产品侧缓解。
- **评测**　技术报告 Table 8 的多选考试平均从基础模型 73.7% 至 RLHF 模型 74.0%。System Card 的内部幻觉评估分别报告相对 GPT-3.5 的开放域和封闭域提升 19、29 个百分点，和公开 TruthfulQA 曲线采用不同协议。
- **适用范围**　报告未公开模型规模、数据构成或足以复现的训练参数。系统卡的风险案例用于说明观察到的现象，缓解测试主要覆盖英文和美国语境，正文多选也不能推出开放回答能力不变。

- [论文页面](https://arxiv.org/abs/2303.08774v6)
- [论文 PDF](https://arxiv.org/pdf/2303.08774v6)
