# How Much Has Embodied AI Progressed? — 论文原文归档

- **类型：** arXiv 预印本
- **原文：** [arXiv:2611.37509v1](https://arxiv.org/abs/2611.37509v1) · [PDF](https://arxiv.org/pdf/2611.37509v1) · [HTML](https://arxiv.org/html/2611.37509v1)
- **项目页：** [RoboElo](https://lalayang123456-ctrl.github.io/roboelo-web/) · [项目页核查](../sites/roboelo.md)
- **作者：** Gang Yang、Nigel Jian Wei Goh（共同第一作者）、Shuo Sun（通讯作者）、Christina Dao Wen Lee、Xinru Wang、Alok Prakash、Chee Leong Teo、Marcelo H. Ang Jr.、Thomas W. Malone
- **机构：** 新加坡国立大学先进机器人中心、新加坡–麻省理工研究与技术联盟（SMART）M3S、麻省理工学院集体智能中心、麻省理工学院斯隆管理学院
- **日期：** arXiv v1 提交于 2026-11-27；PDF 首页标注预印本日期 2026-11-30。数据截点为 2026-11-16。
- **核对范围：** v1 全文 29 页；正文第 1–5 节及附录 A–G。重点核对数据协议、公式 (1)–(2)、校准锚点、图 1–5、表 1、6–8、10、12 与图 21。
- **通读：** 已完成

## 阅读摘记

1. §2.1 / 附录 A：四个仿真基准中，25 个被多基准测过的策略提供联结；原始数据混合公开榜单、论文表和作者复跑。部分得分按各基准的记录口径构造，不能一律解释成任务完成率。
2. §3 / 附录 B：逐任务汇总分与尝试数一起进入带先验的 Rasch testlet 模型；估计通用能力、设定偏移和任务难度，再在不改变预测的前提下设定锚点和零点。
3. 附录 C–E：对同一策略整套隐藏一个基准，比任务均值基线更准确，但与仅使用整榜均分的拟合对平均分预测接近。单臂和双臂互推有明显短板；同模型名下的专用微调也会造成大误差。
4. §2.3–2.5 / 附录 F–G：前沿斜率和饱和日期依赖断点、样本窗及外推假设；动作块、仿真版本、渲染等差异会改变同一 checkpoint 的分数。

对应知识页：[RoboElo 跨基准元分析](../../wiki/entities/paper-roboelo-embodied-ai-progress.md)。
