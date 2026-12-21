# Hindsight is 20/20 · 技术报告原文归档

- **原文：** [arXiv:2512.12818v1](https://arxiv.org/abs/2512.12818v1) · [全文 HTML](https://arxiv.org/html/2512.12818) · [28 页 PDF](https://arxiv.org/pdf/2512.12818.pdf)
- **作者与单位：** Chris Latimer、Nicoló Boschi、Andrew Neeser、Chris Bartholomew、Gaurav Srivastava、Xuan Wang、Naren Ramakrishnan；Vectorize.io、The Washington Post、Virginia Tech。
- **版本：** v1，2025-12-14。
- **核对范围：** §§1–9、图注、表 1–4，及 PDF 附录 A.1–A.5 正文（事实、观点与观测提示；五类裁判提示；Pydantic 输出结构）。未重新运行评测。
- **通读：** 已完成
- **对 wiki 的映射：** [Hindsight 既有项目知识节点](../../wiki/entities/hindsight.md)。

## 摘要与复核备注

- §§3–6：论文将事实、经历、归纳观测和带置信度观点区分；TEMPR 写入/检索，CARA 用检索证据与 bank 配置合成回答和观点。论文设计不是当前所有产品配置的逐项说明。
- 表 3：LongMemEval-S 500 题。同用 GPT-OSS-20B 时，全文上下文 39.0%，Hindsight 83.6%；使用 Gemini-3 Pro 生成答案时为 91.4%。表 4 LoCoMo 分别为 83.18%（OSS-20B）、85.67%（OSS-120B）、89.61%（Gemini-3 路线）；简介中的 85.67% 不归给 20B 行。
- §7.3 与附录 A.4：Hindsight 结果的裁判为 GPT-OSS-120B，部分基线来自不同裁判协议的先前公开报告；不能把它们统称为同一协议独立复测。记忆问答的准确率不等于防止工具操作重复犯错的成功率。
