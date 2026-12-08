# Adversarial discriminative domain adaptation

- **类型：** 论文原文
- **arXiv 与版本：** <https://arxiv.org/abs/1702.05464v1>
- **PDF：** <https://arxiv.org/pdf/1702.05464v1>

- **通读：** 已完成
- **核对范围：** 通读 arXiv:1702.05464v1 正文 §§1–6，含式 1–9、图 1–5 与表 1–3。

## 原文核对

- 表 3 的 13.9% 到 21.1% 是 NYUD 的跨类别平均正确率。枕头和床头柜类别下降，且在部分原先零正确的类别上仍无法恢复。
- ADDA 先训练源域分类器，再固定源映射，使用分离权重及对抗损失拟合目标映射。实验包含数字分类与 RGB 到深度。
- 对应条目：[Adversarial discriminative domain adaptation](../../wiki/entities/paper-as-111-adversarial-discriminative-domain-adaptation.md)
- 源码运行入口：[erictzeng-adda](../repos/erictzeng-adda.md)。
