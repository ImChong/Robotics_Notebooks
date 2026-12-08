# Robots Should Not Start Over｜让机器人复用执行经验

- **作者：** Zeyu Lou、Yanhong Zeng、Shaohan Yu、Yong Wang、Ken Li、Jiazhe Wei、Wende Tan、Yujun Shen、Yukang Cao、Chenyang Si
- **机构：** 南京大学、蚂蚁集团、浙江大学、帝国理工学院、南洋理工大学
- **版本：** arXiv:2612.05284v1，2026-12-03
- **原文：** [HTML](https://arxiv.org/html/2612.05284v1) · [PDF](https://arxiv.org/pdf/2612.05284v1)
- **项目主页：** <https://robbyant-research.github.io/Agentic-SnowBall/>
- **代码：** [官方仓库及核对记录](../repos/agentic-snowball.md)
- **核对范围：** 17 页作者 PDF 正文 §1–5、图 1–7、表 1–3、附录的控制接口、经验管理、评测配置及吐司个案；与官方 README、复现文档对照。
- **通读：** 已完成

## 入库要点

论文并非对执行模型继续预训练。它把实际执行证据组织成条件案例与可复用知识，下一轮执行模型在当前条件下核查是否能复用，并把新证据返回给独立的记忆管理角色。论文的 RoboDojo 五维成绩（过程评分 62.91、成功率 56.50%）、四任务固定库留出对照（35.5% 对 27.3%）、真实 Franka 每任务十次比较（30/40 对 17/40）对应三种独立协议。结果不代表任意本体的泛化成功率。

- **Wiki：** [SnowBall](../../wiki/entities/paper-snowball-robots-should-not-start-over.md)
