# Towards end-to-end automation of AI research

- **原文：** [Nature 正式版](https://doi.org/10.1038/s41586-026-10265-5) · [PMC 正文和 Methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC13017497/) · [同名 arXiv 版本](https://arxiv.org/abs/2606.15497)
- **出版：** Nature 651, 914–919（2026）。Chris Lu、Cong Lu、Robert Tjarko Lange、Yutaro Yamada、Shengran Hu、Jakob Foerster、David Ha、Jeff Clune。
- **机构：** Sakana AI、牛津大学、不列颠哥伦比亚大学、Vector Institute。
- **官方代码：** [模板模式与 Automated Reviewer](https://github.com/SakanaAI/AI-Scientist) · [无模板 BFTS 模式](https://github.com/SakanaAI/AI-Scientist-v2)（核对后者提交 `96bd51617cfdbb494a9fc283af00fe090edfae48`）。
- **核对范围：** 2026-12-03 核对正式版正文、方法、图 1–3、表 1、伦理与代码披露；静态对照无模板模式的入口、实验管理、日志、写作与评审模块。未运行模型或重做作者评测。
- **通读：** 已完成

这篇正式论文同时评估有模板和无模板模式；不把早期模板预印本、无模板工程仓、Nature 正式论文与投稿实验中的三个自动生成稿件混为一谈。无模板版本的实验阶段把计划与代码、运行指标、图表检查和错误都写入搜索记录。实验结果喂给写作与评审，不是权重训练数据。论文的开放声明与当前 BFTS 仓库 LICENSE 文本存在差异，使用或再发布时须核对所用提交的许可证。

**对 Wiki 的映射：** [The AI Scientist（Nature 正式论文）](../../wiki/entities/paper-ai-scientist-nature.md)。
