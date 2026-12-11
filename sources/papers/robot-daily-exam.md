# Robot Daily Exam: Benchmarking Self-Improving Robot-Use Agents in Daily Work

- **类型：** paper
- **作者或维护者：** Jiaji Deng、Hao Chen、Yue Wu、Zhaoyang Liu、Bolin Ding
- **机构：** 阿里巴巴 Token Foundry、腾讯、中国科学院大学
- **核对范围：** arXiv v1；论文 §§3–7 的环境、接口、消融和局限。重点核对已完成，完整正文与所需补充材料尚未全部逐节审阅。
- **通读：** 未完成
- **原文：** [摘要](https://arxiv.org/abs/2612.15352v1) · [PDF](https://arxiv.org/pdf/2612.15352v1) · [HTML](https://arxiv.org/html/2612.15352v1)
- **项目页：** https://robot-daily-exam.com/
- **官方仓：** https://github.com/tapeo-ai/robot-daily-exam/tree/97a381a01ce398979ee573a61b05dd87454312b7
- **附属资源：** [Harbor 任务包](https://hub.harborframework.com/datasets/robot-daily-exam/robot-daily-exam)

## 核心摘录

1. 六个环境各有十个连续工作日；任务与人际反馈由用户模拟器组织。区分低层 motors 和带高层包装的 nav，后续日期在同一个工作区复用笔记与程序；环境中的状态也会延续。 对 wiki 的映射：[核心原理](../../wiki/entities/paper-robot-daily-exam.md#核心原理)。
2. 同一 Codex harness 下，motors 设定中 GPT-6.2 Astra、Sol 的十天物理得分为 31.7%、31.5%，不是日均完成任务数。隔夜清空工作区的消融需按论文的餐厅、超市两场景及 nav 接口阅读。 对 wiki 的映射：[评测与证据](../../wiki/entities/paper-robot-daily-exam.md#评测与证据)。
3. 十天是仿真基准设定，不是实机试验；模型与 harness、接口层级、用户模拟器及跨日状态均应锁定后比较。 对 wiki 的映射：[局限与风险](../../wiki/entities/paper-robot-daily-exam.md#局限与风险)。
