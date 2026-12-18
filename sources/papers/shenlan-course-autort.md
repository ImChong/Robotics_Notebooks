# AutoRT: Embodied Foundation Models for Large Scale Orchestration of Robotic Agents

- **类型：** paper
- **原文：** [论文 PDF](https://arxiv.org/pdf/2401.12963) · [arXiv 摘要](https://arxiv.org/abs/2401.12963)
- **核对范围：** arXiv v2 全文 26 页，正文 §§1–6、附录 A–I；核对表 1–5、架构、护栏、提示与吞吐。
- **通读：** 已完成
- **版本指纹：** SHA-256 `bd001b5d9f6259eb3c4afaeb3cbaba881c961d9eeda59091b492fe85b0d748b5`。
- **作者项目：** https://auto-rt.github.io/

## 核心摘录（归纳）

1. 方法：视觉模型提供场景信息，语言模型提议与选择任务，低层机器人策略执行；调度任务与执行动作是两层。
2. 指标与条件：作者报告多楼宇、多机器人现场采集约 77,000 回合，含自主策略与人工遥操，不是 77,000 次成功。
3. 使用边界：不把大模型的文本约束当认证安全机制；训练数据规模不能代替成功率与干预率。

对 wiki 的映射：[AutoRT：基础模型编排机器人采数](../../wiki/entities/paper-autort.md)。

## 全文复核

七个月跨四座楼覆盖 53 台、同时峰值超过 20 台。表 1 分别记录 73,293 次脚本尝试、3,060 次遥操和 936 次 RT-2 尝试；总量不能当成功数。模型筛选与人监控、急停和关节力停机是不同的防护层。
