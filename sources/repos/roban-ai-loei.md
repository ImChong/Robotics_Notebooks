# Roban-AI/levels-of-embodied-intelligence 官方配套仓库

- **类型：** repo（研究资料与数据验证脚本）
- **固定版本：** [0f30be70a776dceacbb6908f6109a8cbf0468d46](https://github.com/Roban-AI/levels-of-embodied-intelligence/tree/0f30be70a776dceacbb6908f6109a8cbf0468d46)
- **许可：** 仓库根目录 MIT；外部论文和结果不随仓库变更许可。
- **原文：** [论文归档](../papers/loei_arxiv_2612_05701.md) · [项目页归档](../sites/roban-ai-loei.md)
- **内容：** `data/systems.csv`、`audit_decisions.csv`、`breadth_triples.csv`、`gates.json`，双语目录资源数据和模板，以及校验、文档生成与矩阵绘图入口。
- **核验（2026-12-04）：** 固定版本 `sh scripts/validate.sh` 退出 0。覆盖 102 条系统和组件记录、24 条审计、100 条广度记录、12 类 255 个目录条目；检查的是表间一致性、文档生成和图清单哈希，不是重新评测机器人。默认未重绘图，也未运行 arXiv 订阅脚本。
