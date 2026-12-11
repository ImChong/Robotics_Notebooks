# Is Diversity All You Need for Scalable Robotic Manipulation?
- **核对范围：** 已提取并通读 arXiv:2507.06219 PDF 全文（`pdftotext`，97184 字符），核对核心方法、实验设定及开源/代码状态。
- **通读：** 已完成

> 来源归档（ingest · T-RO 操作学习 5 篇精选 第 01/5）

- **标题：** Is Diversity All You Need for Scalable Robotic Manipulation?
- **类型：** paper
- **T-RO 分类：** 01 数据规模化
- **机构：** 香港大学；智元机器人（AgiBot）；北京航空航天大学等
- **出处：** IEEE T-RO 2026, vol. 42, pp. 1872–1883 · arXiv:2507.06219
- **论文链接：** <https://arxiv.org/abs/2507.06219>
- **入库日期：** 2026-07-08
- **一句话说明：** 系统实证 **任务 / 本体 / 演示者** 三维数据多样性对操作 scaling 的影响；提出分布去偏得 **GO-1-Pro**（+15%，等效 2.5× 预训练数据）。

## 核心摘录（策展，非全文）

- **任务多样性** 比单任务演示堆量更关键；多样化任务预训练更利于下游迁移。
- **跨本体预训练非必要**：高质量单本体数据微调时的 scaling 特性可能优于多本体预训练。
- **演示者多样性可能适得其反**：人类示教的速度多模态性（velocity multimodality）干扰策略学习。
- **分布去偏（distribution debiasing）** 消除速度歧义 → **GO-1-Pro**。

## 对 wiki 的映射

- [paper-tro-manip-01-diversity-scaling](../../wiki/entities/paper-tro-manip-01-diversity-scaling.md)
- [tro-manip-category-01-data-scaling](../../wiki/overview/tro-manip-category-01-data-scaling.md)

## 参考来源（原始）

- 论文：<https://arxiv.org/abs/2507.06219>
- 微信公众号编译：[wechat_shenlan_tro_manip_5_papers_survey.md](../blogs/wechat_shenlan_tro_manip_5_papers_survey.md)
