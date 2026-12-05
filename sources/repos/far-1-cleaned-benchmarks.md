# amazon-far/far-1-cleaned-benchmarks

- **来源：** [官方仓库及快照](https://github.com/amazon-far/far-1-cleaned-benchmarks/tree/ea0b3ac920e37ad729f724e1063e56a4492f6627)。
- **许可：** 该仓的标签、ID 列表和文档为 CC BY-NC 4.0；原基准使用各自条款。
- **核对范围：** README、LICENSE、docs/labels.md、四个基准目录的 README 与 JSONL、EgoPlan-Bench2 原始抽样索引。
- **通读：** 已完成

- ERQA、RefSpatial、Where2Place、EgoPlan-Bench2 的标签数据分别为 54、150、49、41 条，来自不同原始版本和 ID 约定。
- 标签表记录疑似问题项和分类，不包含原图片、题目、掩码，也不提供更正后的答案。按公开说明排除标记样本能构建过滤子集，但既不等于原始排行榜，也不等于报告附录 D.5 使用了更正答案和重画掩码的版本。
- 该仓没有 FAR-1 权重、训练／推理脚本或自带可执行评测器。验证仅解析固定快照的 JSONL 记录，未运行评测。
- [技术报告](../papers/far_1_amazon_technical_report_2026_12_04.md) · [官方发布博客](../blogs/amazon_far_1_base.md)。
