# Cognition on Graph: Navigating Massive Knowledge Space via Cognitive Cycles and Bidirectional Graph-Text Synergy

- **论文：** [EMNLP 2026 正式版](https://aclanthology.org/2026.emnlp-main.1386/) · [DOI](https://doi.org/10.18653/2026.emnlp-main.1386) · [arXiv:2609.12791v1](https://arxiv.org/abs/2609.12791v1)
- **作者：** Gengxian Zhou、Jian Xu、Zichen Tang、Shiming Xiang、Haihong E、Cheng-Lin Liu
- **机构：** 北京邮电大学、中关村学院、中国科学院自动化研究所、中国科学院大学人工智能学院
- **代码：** <https://github.com/zhougengxian/CoG>
- **数据：** <https://huggingface.co/datasets/zhougengxian/CoG-Evaluation-Data>
- **通读：** 已完成
- **核对范围：** arXiv v1 32页，正文1–5、Limitations、References、附录A–K（含所有表1–29、图1–6、Algorithm1、提示词和案例）；正式 ACL 32页 PDF 的文本 token 多重集合对照仅页码、arXiv版头和正式会议版权页脚改变，关键表及实验设置一致。
- **核验日期：** 2026-12-25

## 核读结论

- CoG 用免额外训练的计划、图文检索、综合判断与反思循环；从原问题产生对应的子查询与锚点，Notebook、Candidate Pool、History 跨轮保留，文本发现新实体再进入KG。实际KG May 2024预处理为89.3M实体、823.7M关系与562M属性边（共约1.386B），表1的115M/1.7B是大图总体量；非知识图谱全部由LLM建成。Wikipedia实时检索约7.1M篇、5B词。
- 七任务共5,174道，Qwen3-32B non-thinking；最大4轮、宽5、候选20、每section top3。表2 CoG 74.70/42.87/55.26/81.75/85.20/51.95/27.80，七任务宏平均59.93%，五个榜首，QALD及WebQSP略低DoG。表3六任务平均56.30%（不含WebQSP），去文本48.38%、去KG49.38%、去文本引导51.36%；去planning KGQAGen反升，不是每任务均必要。
- 表4/9的8B为六任务平均50.97%，KGQAGen和CWQ抽300题、闭源每任务100题，无WebQSP，不能同完整七任务59.93直接比较。表5平均访问唯一文档32.5→2.6（约12.4倍减少），非端到端提速；表11中位每问80.7–285.1秒、14,204–38,876 token，ToG-2 42.7–109.7秒。表7/8 judge61.63%/F1 49.87%；表I人工评估EM正确路径89.1%完全正确、3.6%严重误判，外因71.1%仅在人工错误子样本，不应泛化全量。
- 源码与附录均明确 EM 在本工作评测中允许字符串匹配，代码甚至双向子串、忽略空格和大小写；不能等同严格字符串完全相等或来源链正确。原始日志未重评整套任务。
- 作者未报告机器人控制或现场验证；可作为机器人知识检索/工程问答设计参考，而不是动作策略。

[独立节点](../../wiki/entities/paper-cognition-on-graph.md)；[代码及数据归档](../repos/cognition-on-graph.md)。
