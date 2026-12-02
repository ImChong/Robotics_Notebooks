# Maco-RL: Scaling Agent Capabilities with Mixed-Task Reinforcement Learning

- **类型：** paper
- **作者：** Jiacheng Zhang、Qixing Zhou、Haiyang Wang、Qipeng Gu、Shuzhe Wu、Feiyang Pan、Lue Fan、Dandan Tu、Zhaoxiang Zhang
- **机构：** 中国科学院自动化研究所、华为技术有限公司
- **版本：** arXiv:2611.34703v2，2026-11-26；v1 于 2026-11-25 提交
- **链接：** [摘要](https://arxiv.org/abs/2611.34703v2) · [PDF](https://arxiv.org/pdf/2611.34703v2) · [HTML](https://arxiv.org/html/2611.34703v2)
- **项目页：** [官方项目主页](https://libercoders.github.io/Maco-RL/) · [站点核查](../sites/maco-rl.md)
- **官方仓库：** [LiberCoders/Maco-RL](https://github.com/LiberCoders/Maco-RL) · [开放范围核查](../repos/maco-rl.md)
- **核对范围：** 2026-12-02 核对 PDF 全文 34 页及 HTML，覆盖正文 §1–5 和附录 A–G。
- **通读：** 已完成

## 核心内容与映射

- §3、附录 A–B：按环境并发采样与按配额混合更新分开；按任务掌握程度分池的是任务实例，不是旧轨迹。见[核心原理](../../wiki/entities/paper-maco-rl.md#核心原理)。
- §4、附录 C–D：表 1 的 Overall 与三任务成本比较采用不同指标；配对区间也有独立的 Claw-Anything 共同子集口径。见[实验与结果](../../wiki/entities/paper-maco-rl.md#实验与结果)。
- 附录 E–G：作者分析了工具交互行为变化，以及评测泄漏和判分偏差对奖励信号的影响；共享策略得分不能替代环境隔离和独立验收。
