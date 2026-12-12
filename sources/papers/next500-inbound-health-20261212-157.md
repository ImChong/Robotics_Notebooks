# MiMo-V2.6（Scaling RL Toward Self-Improvement）：原文核对

- **类型：** papers
- **固定原文：** <https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-RL/resolve/main/MiMo_V2_6_technical_report.pdf>
- **核对范围：** 官方技术报告的模型配置、通用训练吞吐、模型发布及普通评测。
- **通读：** 已完成

报告把扩大 RL 批量、环境覆盖和评分器算力作为三条轴；每步约 25K 序列不是独立任务数。

审查模型公布的推理入口与报告的训练环境是否相同。

核对只总结一般模型设计、发布与评估边界，不提供安全测试自动化或工具操作路径。
