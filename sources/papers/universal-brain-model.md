# Universal Brain Model: a unified architecture to scale with human brain activity

- **类型：** paper
- **团队：** Meta FAIR Brain & AI 团队及合作者
- **作者：** Hubert Banville、Stéphane d’Ascoli、Simon Dahan、Julien Gadonneix、Bruno Aristimunha（共同贡献）等；完整作者与署名见报告首页。
- **原文：** [官方固定版本 PDF](https://github.com/facebookresearch/universal-brain/blob/8bb91c7dfe6336eb3839436aee4568d4b9bad0ed/paper/universal_brain_model.pdf)，59 页；2026-12-09 随仓发布。未核实单独 arXiv 编号。
- **项目页：** https://aidemos.atmeta.com/universal-brain/
- **官方仓：** https://github.com/facebookresearch/universal-brain/tree/8bb91c7dfe6336eb3839436aee4568d4b9bad0ed
- **核对范围：** 正文 §§1–4（架构、训练数据、下游评测及局限），附录 A.1 评测指标和数据拆分、A.4–A.5 训练配方和模型卡、C.2 评测局限；结合图 2–5、表 S5–S6。
- **通读：** 已完成

## 核心摘录

1. 训练数据为 526 项研究的 113.1k 小时记录，38.1k 按研究计数；设备前端不同，编码器共享。 对 wiki 的映射：[核心机制](../../wiki/entities/paper-universal-brain-model.md#核心机制)。
2. 论文 large 在全量微调后五个设备综合分榜第一，73% 的 132 个任务与设备组合跻身前三。设备综合分不是通用准确率。 对 wiki 的映射：[评测与证据](../../wiki/entities/paper-universal-brain-model.md#评测与证据)。
3. 公开 v0.1 权重是获准释放研究子集上的四个较小型号，不是论文运行。代码 MIT，权重 CC BY-NC 4.0，数据各自适用上游条款。 对 wiki 的映射：[工程实践](../../wiki/entities/paper-universal-brain-model.md#工程实践)。
