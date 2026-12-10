# WorldTruth: Benchmarking Failure Fidelity in Robotic World Models

- **类型：** paper
- **作者或维护者：** WorldMind Team
- **机构：** 同济大学、WorldMind 团队
- **核对范围：** arXiv v1，38 页，正文和补充材料，表 2–4、S4–S7 及自动评估提示
- **通读：** 已完成
- **原文：** [摘要](https://arxiv.org/abs/2612.11851v1) · [PDF](https://arxiv.org/pdf/2612.11851v1) · [HTML](https://arxiv.org/html/2612.11851v1)
- **官方仓：** https://github.com/worldtruth-benchmark/WorldTruth
- **项目页：** https://worldtruth-benchmark.github.io/
- **附属资源：** https://huggingface.co/datasets/worldtruth-benchmark/WorldTruth-Challenge

## 核心摘录

1. 利用程序模板在 RoboTwin 场景中构造异常，然后通过代理检查与人工确认打标签。基准覆盖 50 个任务、14 类失败和 506 个任务特定模板；117,128 是记录帧数，不是独立任务数。动作条件与文本条件使用不同的输入契约，应在各自赛道比较。 对 wiki 的映射：[详情](../../wiki/entities/paper-worldtruth.md#核心原理)。
2. 表 3 的动作条件轨中，Ctrl-World 加文本的 FEP 为 66.53%，只统计得到有效判定的样本。附录将 unknown 分别当作不匹配或匹配给出上下界。成功场景 RoboTwin-Clean50 并无目标失败，表 4 不报 FEP。 对 wiki 的映射：[详情](../../wiki/entities/paper-worldtruth.md#评测)。
3. 补充表 S4 中动作赛道人评共识与自动 FEP 判断的一致率为 75.54%；自动把 77 个标为 match，两位人工分别标 46 个，表明自动结果有高估倾向。视觉顺滑或者高 PSNR 不能代替目标失败保留；建议另外记录是否生成了约束上合理但任务目标错误的结果。 对 wiki 的映射：[详情](../../wiki/entities/paper-worldtruth.md#对比与消融)。
