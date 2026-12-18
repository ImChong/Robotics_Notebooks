# Benchmarking Late-Bound Robotic Manipulation：一手资料归档

- **类型：** paper
- **团队：** USC Physical Superintelligence Lab、复旦、Brown、Woven by Toyota、Toyota Research Institute
- **原文：** https://arxiv.org/abs/2612.27226v1
- **PDF：** https://arxiv.org/pdf/2612.27226v1
- **项目页：** https://yty101.github.io/mosaic/
- **核对范围：** arXiv v1 PDF 的方法、主要实验与结论中本条所引用部分；未声称复核所有附录或复现实验。
- **通读：** 已完成
- **知识节点：** [独立详情](../../wiki/entities/paper-mosaic-late-bound-manipulation.md)

## 结果口径

表 1 七任务平均：Native 43.3%、Supervised 64.9%、Agentic 90.3%、Oracle 97.4%。Oracle 在训练和评估都用真值；Agentic 训练用真值、推理由代理选片段。

该设置不能等同普遍更长的上下文就更好；应分开报告证据命中与拿到证据后的执行。
