# Ground Agents in Business Context with NVIDIA Auto-Ontology

- **官方原文：** https://developer.nvidia.com/blog/ground-agents-in-business-context-with-nvidia-auto-ontology/
- **日期：** 2026-12-17
- **作者：** Cameron Afzal、Lio Fleishman、Isabel Hulseman、Adi Geva、Inna Tokarev Sela
- **机构：** 英伟达（NVIDIA）
- **核对日期：** 2026-12-24
- **核对范围：** 完整技术博文正文、四工具包表、四个流程/图谱图注、WWI 示例、榜单表与比较条件、三类跨产品应用示例、作者与项目链接；另核对官方 [BEAVER](https://beaverbench.github.io/#leaderboard) 与 [BIRD-Interact](https://bird-interact.github.io/) 基准定义。数值采用博文明确标注截至 2026-12-10 的提交快照；非实时榜单或独立运行结果。BEAVER 项目榜单搜索索引亦列出对应提交；BIRD 页面正文未直接展开动态榜单条目。
- **通读：** 已完成

## 摘要与证据边界

官方发布描述可人工校核的业务语义层，将术语、物理数据字段、关联、口径、来源及审核状态统一表示。WWI 文档中的例题报告三条发票明细合计 588.80 美元；广告花费缺失时不能据此计算广告回报。表 2 报告 Claude Opus 5.5 配合 Auto Ontology 在 agentic stress + follow-up 的 BIRD-Interact 排名 #2（24.9% SR），在 BEAVER Setting 0 排名 #1（14.1% execution accuracy）。这两项指标及数据不同，排名是完整系统比较；不能换算成同模型本体前后的提升。博文说明 token efficiency 评测为规划项。三个组合实例分别涉及库存分配、金融数据研究和合成账单审查，不构成机器人控制验证。

- [官方代码归档](../repos/nvidia-auto-ontology.md)
- [官方评测工具](../repos/nvidia-auto-ontology-eval.md)
- [知识节点](../../wiki/entities/nvidia-auto-ontology.md)
