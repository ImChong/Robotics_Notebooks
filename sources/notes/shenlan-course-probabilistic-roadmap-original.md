# Probabilistic Roadmap Planning 一手资料归档

- **原文：** [作者或项目维护方资料](https://www.kavrakilab.org/publications/kavraki-svestka1996probabilistic-roadmaps-for.pdf)
- **核对范围：** 通读 Kavraki Lab 托管 40 页作者版本，§§1–7 和图 1–12，用逐页 OCR 核对构图、碰撞边、random-bounce 扩展与限时查询，原稿无技术附录。
- **通读：** 已完成

PRM 把构图和查询拆开。典型多查询关心固定场景的路线图复用，与 RRT 按查询长树不同。

对 wiki 的映射：[概率路线图 PRM](../../wiki/methods/probabilistic-roadmap.md)。

## 全文复核

原始 PRM 的 learning 指构建与扩展路线图，不是学习控制策略。基础构图仅连接不同连通分量以省环；原版假设静态环境，动态障碍的可用性不属于这篇验证。
