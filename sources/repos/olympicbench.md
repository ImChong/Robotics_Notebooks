# OlympicBench: Can Agents Win Olympic Events?

- **类型：** repo
- **作者或维护者：** OlympicBench 贡献者（GitHub reacher-z）
- **机构：** 项目维护者未在官方仓 README 标注统一机构
- **核对范围：** 官方仓 README、网站、Harbor 长跳任务的 public_eval.py 与 tests/grade.py，核对公开榜单的范围和评分阈值
- **通读：** 已完成
- **官方仓：** https://github.com/reacher-z/OlympicBench
- **项目页：** https://olympicbench.com/
- **固定源码入口：** [harbor_tasks/olympics-long-jump/tests/grade.py](https://github.com/reacher-z/OlympicBench/blob/e4ad1b284201dfb3aca38c6afc0e404a747f6ef5/harbor_tasks/olympics-long-jump/tests/grade.py)
- **附属资源：** https://hub.harborframework.com/orgs/olympicbench/datasets/OlympicBench

## 核心摘录

1. v1.3.0 公开任务定义、基准评测与回放，仓库的评分在不同体育项目的量纲与锚点之间换算。以跳远为例，公开评测工具用 nominal seed 0 调试，正式评分由另一入口加载指定种子，汇总多次有效结果。 对 wiki 的映射：[详情](../../wiki/entities/olympicbench.md#核心原理)。
2. 公开榜单覆盖的是早期 13 个项目；列出的参评模型最好通过 9/13，手写参考策略另列 13/13。v1.3.0 任务包有 19 项，不能把早期分数换成 9/19。结果全为 43 DoF MuJoCo 模拟 G1，不是真机体育能力。 对 wiki 的映射：[详情](../../wiki/entities/olympicbench.md#评测)。
3. 公开分数锚点为 650 分及至少 3/5 有效种子，并须没有完整性违规。和其他工作比较时要保留项目版本、尝试有效性、是否使用参考策略及种子配置；人类纪录只是评分刻度。 对 wiki 的映射：[详情](../../wiki/entities/olympicbench.md#对比与消融)。
