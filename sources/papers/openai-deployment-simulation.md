# Predicting LLM Safety Before Release by Simulating Deployment | 用部署模拟在发布前评估模型安全行为

- **发布方：** OpenAI；作者 Marcus Williams 等。
- **日期：** 2026-07-08（论文 v1；官方博客 2026-06-16）。
- **原文：** [OpenAI 官方全文](https://openai.com/index/deployment-simulation/) · [arXiv v1](https://arxiv.org/abs/2607.07184v1) · [HTML](https://arxiv.org/html/2607.07184v1) · [PDF](https://arxiv.org/pdf/2607.07184v1)。
- **核对范围：** OpenAI 配套全文（2026-06-16），及 arXiv v1 正文 §1–5 和附录 A–G：方法、预注册、校准、细分类、数据来源与限制。
- **通读：** 已完成

## 证据定位

固定脱敏的历史会话前缀，用候选模型重新采样下一条回复，再与上线后的汇总结果比较。约 130 万条脱敏会话；GPT-5.4 Thinking 的 20 类结果采用对验证结果盲测的预注册分析（预测在模型发布后、查看留出生产数据前冻结），前三个版本为回顾分析。汇总中位倍率误差约 1.5×，不是单类误差上界；这一前瞻实验的总体平均负对数似然未优于直接沿用上一版本发生率的基线。

- **映射：** [用部署模拟在发布前评估模型安全行为](../../wiki/entities/paper-openai-deployment-simulation.md)。
