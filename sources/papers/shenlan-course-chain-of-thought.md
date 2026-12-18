# Chain-of-Thought Prompting Elicits Reasoning in Large Language Models

- **类型：** paper
- **原文：** [论文 PDF](https://arxiv.org/pdf/2201.11903) · [arXiv 摘要](https://arxiv.org/abs/2201.11903)
- **核对范围：** 下载并核对作者 PDF（43 页，v6）标题、方法与本文引用的评测口径；尚未完成逐节、全部实验与附录复读。
- **通读：** 未完成
- **版本指纹：** SHA-256 `7d9f878c23b460e4566aa4ec9201b1abfb3b8faefb2b1356e411cb90fef72a12`。

## 核心摘录（归纳）

1. 方法：将中间推理作为提示示例的一部分，以区别于只给输入输出的少样本提示。
2. 指标与条件：原论文测试算术、常识和符号任务；机器人规划另读 ECoT，不能由 GSM8K 成绩推断具身表现。
3. 使用边界：生成的解释不是可验证计划或忠实内部机制；机器人动作仍要检查状态、可达性和约束。

对 wiki 的映射：[链式思考提示：语言推理基线](../../wiki/entities/paper-chain-of-thought.md)。
