# Chain-of-Thought Prompting Elicits Reasoning in Large Language Models

- **类型：** paper
- **原文：** [论文 PDF](https://arxiv.org/pdf/2201.11903) · [arXiv 摘要](https://arxiv.org/abs/2201.11903)
- **核对范围：** arXiv v6 全文 43 页，正文 §§1–8、附录 A–H；核对模型规模与提示敏感性、消融、错误分析、复现数据、提示示例和 SayCan 表 28。
- **通读：** 已完成
- **版本指纹：** SHA-256 `7d9f878c23b460e4566aa4ec9201b1abfb3b8faefb2b1356e411cb90fef72a12`。

## 核心摘录（归纳）

1. 方法：将中间推理作为提示示例的一部分，以区别于只给输入输出的少样本提示。
2. 指标与条件：原论文测试算术、常识和符号任务；机器人规划另读 ECoT，不能由 GSM8K 成绩推断具身表现。
3. 使用边界：生成的解释不是可验证计划或忠实内部机制；机器人动作仍要检查状态、可达性和约束。

对 wiki 的映射：[链式思考提示：语言推理基线](../../wiki/entities/paper-chain-of-thought.md)。

## 全文复核

PaLM 540B 在不调用外部计算器的 GSM8K 上从 17.9% 到 56.9%。SayCan 在文本到离散动作序列协议下从 80.8% 到 91.7%，不是另一次真机闭环成功率。解释放在答案后不产生同等收益。
