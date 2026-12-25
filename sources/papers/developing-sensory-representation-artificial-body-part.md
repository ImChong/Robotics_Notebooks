# Developing a sensory representation of an artificial body part

- **正式原文：** [Nature Communications 17, 12353 (2026)](https://doi.org/10.1038/s41467-026-79436-2) · [PMC 全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC13895299/)
- **预印本：** [bioRxiv 2025.06.16.658246 v1](https://doi.org/10.1101/2025.06.16.658246)，以下以正式版为准
- **作者：** Lucy Dowdall、Maria Molina-Sanchez、Giulia Dominijanni、Edmund da Silva、Viktorija Pavalkyte、Ema Jugovic、Matteo Bianchi、Fumiya Iida、Dani Clode、Tamar R. Makin
- **机构：** 剑桥大学 MRC Cognition and Brain Sciences Unit、伦敦大学学院认知神经科学研究所、洛桑联邦理工学院 Neuro-X Institute、比萨大学 E. Piaggio 研究中心和信息工程系、剑桥大学工程系、Dani Clode Design
- **日期：** 2026-12-21 正式发表
- **数据与研究材料：** [OSF c76xd](https://osf.io/c76xd/)
- **通读：** 已完成
- **核对范围：** 正式 PDF 16 页（Introduction、Results、Discussion、Methods、数据/代码声明、图1–6、106项参考文献），来源为 PMC Open Access S3 [正式PDF](https://pmc-oa-opendata.s3.amazonaws.com/PMC13895299.1/PMC13895299.1.pdf)；出版社入口本次返回 HTTP503。正式版配套 [11页补充材料](https://pmc-oa-opendata.s3.amazonaws.com/PMC13895299.1/41467_2026_79436_MOESM1_ESM.pdf) 含图 S1–S6、表 S1、问卷三页（图像核查）及补充结果；[4页 reporting summary](https://pmc-oa-opendata.s3.amazonaws.com/PMC13895299.1/41467_2026_79436_MOESM2_ESM.pdf) 和[1页同行评审文件](https://pmc-oa-opendata.s3.amazonaws.com/PMC13895299.1/41467_2026_79436_MOESM3_ESM.pdf)；同行评审文件说明此前另一刊评审、正式刊未追加评审。实际读取 [Source Data xlsx](https://pmc-oa-opendata.s3.amazonaws.com/PMC13895299.1/41467_2026_79436_MOESM4_ESM.xlsx) 15 sheets，复算图6配对相关；OSF 匿名 API 项目与全部可见目录清单核对。无原始 fMRI 运行、无硬件试验。
- **核验日期：** 2026-12-25

## 核读结论及限制

- 102名健康成人并非同一训练试验：22材料感知（纹理排除2，实际20）、50训练（D6 n=30/键盘 n=20）、20独立ROI、10生物拇指感知对照；新手训练样本在前测约10分钟熟悉。7天每天约2h。
- 2-DoF D6 通过左右大脚趾压力传感器操纵，装在右手尺侧；触觉由佩戴结构自然传至皮肤，装置不提供主动传感器→触觉反馈，实验中的振动器和变形测量是刺激/实验装备而非装置自身感觉系统。TOJ 相对生物指对 JND 无显著差异且 Bayes 因子支持零假设；材料识别通过，但生物拇指对照更好。
- 3T fMRI S1 的 RSA/crossnobis：D6与掌的距离显著大于0（n=48），并不证明新的独立皮层区。训练后D6与生物5指距离下降（F=8.08, p=.005），掌距离没有显著训练交互；TOJ无进一步改善，主观躯体感觉上升但所有权/身体意象没有正向证据。无法拆分间接反馈、训练与操控条件的因果贡献，长期稳定性未知。
- 公开 Source Data 的 Figure6b_6C 按同一匿名编码，只使用 pre/post 均有两项值的完整配对，复算 D6 29人 r=-0.4410208394、键盘16人 r=-0.2600160606，与文中一致；两组相关差异 p=.54 不显著。此为数据复算，不是重新执行完整分析。
- 作者称 OSF 有定制分析代码。实测公开项目可匿名列出 Materials/Questionnaires、shared_protocol、另一研究的 processed generalisation CSV（11文件）；未见该篇全部脚本/原始影像，项目无 node_license。正式论文 Source Data 已实际下载，但不可声称分析代码完整公开。论文 CC BY4.0 不自动覆盖硬件、原始影像及其他材料。

对应 [论文知识页](../../wiki/entities/paper-artificial-body-part-sensory-representation.md)。
