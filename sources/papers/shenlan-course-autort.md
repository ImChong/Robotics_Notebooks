# AutoRT: Embodied Foundation Models for Large Scale Orchestration of Robotic Agents

- **类型：** paper
- **原文：** [论文 PDF](https://arxiv.org/pdf/2401.12963) · [arXiv 摘要](https://arxiv.org/abs/2401.12963)
- **核对范围：** 下载并核对作者 PDF（26 页，v2）标题、方法与本文引用的评测口径；尚未完成逐节、全部实验与附录复读。
- **通读：** 未完成
- **版本指纹：** SHA-256 `bd001b5d9f6259eb3c4afaeb3cbaba881c961d9eeda59091b492fe85b0d748b5`。
- **作者项目：** https://auto-rt.github.io/

## 核心摘录（归纳）

1. 方法：视觉模型提供场景信息，语言模型提议与选择任务，低层机器人策略执行；调度任务与执行动作是两层。
2. 指标与条件：作者报告多楼宇、多机器人现场采集约 77,000 回合，含自主策略与人工遥操，不是 77,000 次成功。
3. 使用边界：不把大模型的文本约束当认证安全机制；训练数据规模不能代替成功率与干预率。

对 wiki 的映射：[AutoRT：基础模型编排机器人采数](../../wiki/entities/paper-autort.md)。
