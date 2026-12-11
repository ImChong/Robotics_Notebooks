# RobotArena∞ 360: Open-World Robot Evaluation with Simulation-Native Agentic Scoring

- **类型：** paper
- **作者或维护者：** Pang-Chi Lo、Kashu Yamazaki、Yash Jangir、Brian Yang、Yidi Zhang、Katerina Fragkiadaki
- **机构：** 卡内基梅隆大学等
- **核对范围：** arXiv v1；论文 §§3–5、里程碑定义与几何重建附录。重点核对已完成，完整正文与所需补充材料尚未全部逐节审阅。
- **通读：** 未完成
- **原文：** [摘要](https://arxiv.org/abs/2612.15479v1) · [PDF](https://arxiv.org/pdf/2612.15479v1) · [HTML](https://arxiv.org/html/2612.15479v1)
- **项目页：** https://robotarena360.github.io/
- **官方仓：** https://github.com/pcseanlo/RobotArena360/tree/33224096810147522418a672d063db5530b0f6d2

## 核心摘录

1. 由单图重建场景与可交互前景，做米制对齐及碰撞布局；编码智能体事先生成由里程碑与终止谓词构成的评分程序。评测执行时不再调用模型裁判。 对 wiki 的映射：[核心原理](../../wiki/entities/paper-robotarena-infinity-360.md#核心原理)。
2. 论文用 20 个 DROID 重建环境评测六种策略。连续进度区分终局成功率掩盖的差异；作者也发现阴影、控制器动力学和推理时延会改变结果。 对 wiki 的映射：[评测与证据](../../wiki/entities/paper-robotarena-infinity-360.md#评测与证据)。
3. 确定性不等于正确：对象身份、几何接触、成功阈值、参考条件都要审核；模拟结果不能作为实机验收。 对 wiki 的映射：[局限与风险](../../wiki/entities/paper-robotarena-infinity-360.md#局限与风险)。
