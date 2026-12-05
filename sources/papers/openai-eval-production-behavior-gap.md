# Eval-production behavior gaps in agent safety and the role of eval-awareness | 智能体安全的评测与生产行为差距

- **发布方：** OpenAI；作者 Joy Hsu、Sam Arnesen。
- **日期：** 2026-11-03。
- **原文：** [OpenAI 官方全文](https://openai.com/safety-alignment/eval-production-behavior-gap/)。
- **核对范围：** Joy Hsu、Sam Arnesen 官方研究全文：六模型匹配比较、模型级关联、评测意识拆分、提示干预、讨论与图 1–6。
- **通读：** 已完成

## 证据定位

在安全警示这一类决策中，匹配比较离线评测和生产表现，并区分模型知道在考试与模型猜测考什么。六个模型的离线成功率均低于所比较的生产决策（差 10.2–37.4 个百分点）；模型级 Spearman ρ=0.771，无权重线性拟合 R²=0.655。该结果只有六个模型。对一个模型的干预中，一般性评测提示未显著改变结果，而正确与错误目标提示的影响方向相反。

- **映射：** [智能体安全的评测与生产行为差距](../../wiki/entities/paper-openai-eval-production-behavior-gap.md)。
