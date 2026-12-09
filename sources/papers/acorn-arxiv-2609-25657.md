# ACORN：面向 AI 辅助生物多样性调查的定向复核

- **原文：** [arXiv v2](https://arxiv.org/abs/2609.25657v2) · [PDF](https://arxiv.org/pdf/2609.25657v2) · [NeurIPS 2026 口头报告页](https://neurips.cc/virtual/2026/loc/atlanta/oral/181156)
- **作者与机构：** Timm Haucke、Lauren Harrell、Justin Kay、Mary Clapp、Sara Beery；MIT、Google Research、The Institute for Bird Populations。
- **日期：** 2026-09-22 首投，2026-12-01 更新至 v2。
- **代码：** [官方代码归档](../repos/acorn-targeted-review.md)。
- **会议：** NeurIPS 2026 主会最佳论文（亚特兰大），见[组委会公告](https://blog.neurips.cc/2026/12/08/neurips-2026-best-paper-awards/)。
- **核对范围：** arXiv v2 正文第 1–6 节、附录 A–J，重点复核观测单位、复核预算、全标签基线、停止规则、变化测试与定量口径。
- **通读：** 已完成

## 摘录与映射

1. §3：对连续分数先做独立校准，再将贝叶斯因子传给占域模型。专家标签替换观测级分数证据，原分数仍可用于校准，不重复计入占域似然。对 wiki 的映射：[ACORN](../../wiki/entities/paper-acorn-targeted-review.md)。
2. §4：全标签 Bernoulli 后验是对照对象，非真实生态状态。按物种分别评估占域概率、站点排序、占域系数与探测系数，阈值根据数据集区分。对 wiki 的映射：[评测口径](../../wiki/methods/ai-benchmark-evaluation.md)。
3. §5、附录 D/E/G/I：复核节省是预算与观测单位条件下的结果，探测系数进展可能比最高分优先更慢；仅看声学最高分子窗可能漏标，跨环境分数偏移可能使站点预测变差。对 wiki 的映射：[数据管线](../../wiki/methods/robot-learning-data-pipelines.md)。
