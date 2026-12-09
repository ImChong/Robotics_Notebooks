# Structuring Robotic Harnesses Through Adversarial and Collaborative Play

- **类型：** paper
- **作者：** Hanjun Yoo、Kelvin Li、Kian Hosseinkhani、Kaito Suzuki、Youngwoon Lee、Ke Li、Trevor Darrell、Roei Herzig
- **机构：** 加州大学伯克利分校（UC Berkeley）、西蒙菲莎大学（Simon Fraser University）、首尔大学（Seoul National University）
- **版本：** arXiv:2611.37676v1（2026-11-27）
- **原文：** [摘要](https://arxiv.org/abs/2611.37676v1) · [HTML](https://arxiv.org/html/2611.37676v1) · [PDF](https://arxiv.org/pdf/2611.37676v1)
- **项目页：** https://rally-robot.github.io/
- **代码：** https://github.com/rally-robot/rally
- **核对范围：** 正文 §1–5；附录 A 的场景有效性、候选入选和实验预算，B 的 RoboTwin / 消融 / 逐任务数据及案例，C 基准、D 对照、E 真机设置。
- **通读：** 已完成

## 原文核对

1. 对抗与协作的关键差别是任务成功函数是否变化；二者都在开发期搜索而后执行冻结策略。
2. 表 1 的扰动结果按任务宏平均，MAX 按 Base 与 Dynamic 均值汇入；合作以 task 0 开始，评其余九个任务，测试不等同于加入的开发任务。
3. 表 5 一台 Franka、每条件 20 次；遮挡 14/20、移动目标 20/20，四个新任务共 74/80。附录 E 说明场景相机与腕相机。
4. 工具错误可能误导 Alice；研究不更新工具本身，搜索受提供的资产和人工变例指南限制。

对 wiki 的映射：[独立论文详情](../../wiki/entities/paper-rally.md)。
