# Agentic Geometric Perception

- **类型：** arXiv v1 预印本
- **原文：** [arXiv:2612.06322v1](https://arxiv.org/abs/2612.06322v1) · [HTML](https://arxiv.org/html/2612.06322v1) · [PDF](https://arxiv.org/pdf/2612.06322v1)
- **官方项目页：** [agentic-geometric-perception](https://agentic-geometric-perception.github.io/) · [项目归档](../sites/agentic-geometric-perception.md)
- **复现说明：** [固定仓库目录归档](../repos/nvlabs-spatialclaw-agentic-geometric-perception.md)
- **作者：** Seokju Cho、Chan Hee Song、Abhishek Badki、Hang Su、Bowen Wen、Ryo Hachiuma、Byung-Kwan Lee、Siyi Chen、Valts Blukis、Chiao-An Yang、Sifei Liu、Stan Birchfield、Jan Kautz、Seungryong Kim、Yu-Chiang Frank Wang、Min-Hung Chen
- **机构：** NVIDIA、密歇根大学安娜堡分校、普渡大学、KAIST
- **版本日期：** 2026-12-03
- **核对范围：** 32 页：正文 §§1–6、表 1–4、附录 A–F（工具、评估协议、完整对照、案例与局限）
- **通读：** 已完成

## 版本与方法事实

1. 给单个样本和任务说明，包括输入、目标、格式、工具、时间预算；不提供该样本真值。
2. 编码智能体在隔离环境调用现成感知模型或经典几何，把中间结果作为下一轮证据，可切换匹配、轨迹或渲染等策略。
3. 工具返回格式和诊断；评测器脱离推断，以官方指标评分。较大的基准按固定种子抽样，所有比较用同样的输入。

## 评测与许可

| 证据 | 作者报告 | 使用条件 |
| --- | --- | --- |
| 表 1：12 项任务、16 个设置 | GPT-6 Astra 实例在 15 个设置超过所比最强单一方法 | 不是平均提升 5.8×，最大倍率绑定特定任务和度量 |
| 表 3：逐样本 oracle | 在其中 15 个有可比结果设置里优于使用真值选最强三方法之一的 oracle 中的 12 个 | 表明某些增益来自工具组合和几何约束，并不覆盖所有样本 |
| 表 4：HAMMER 深度 | 最强传统对照 71.4；带学习工具实例 68.6，去除学习工具 75.1 | 工具并非越多越好，要报告退步项 |

论文为 CC BY 4.0；工具模型许可各自独立。

## 对 wiki 的映射

- [智能体式几何感知：为每个输入搜索推断程序](../../wiki/entities/paper-agentic-geometric-perception.md)
