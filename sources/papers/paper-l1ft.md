# You Only Denoise Once：一手资料归档

- **类型：** paper
- **团队：** UC San Diego、Adobe 等
- **原文：** https://arxiv.org/abs/2612.27170v1
- **PDF：** https://arxiv.org/pdf/2612.27170v1
- **项目页：** https://haodong2000.github.io/L1FT/
- **核对范围：** arXiv v1 PDF 的方法、主要实验与结论中本条所引用部分；未声称复核所有附录或复现实验。
- **通读：** 已完成
- **知识节点：** [独立详情](../../wiki/entities/paper-l1ft.md)

## 结果口径

原生单步截断不是微调。RoboTwin 2.0 上，与原生单步相比三个模型分别高 22.2、57.4、24.6 个百分点；与原多步策略相比报告推理加速 3.3–4.3 倍。

硬件加速组合 15.6–24.4 倍不含 I/O，不等于传感到电机加速；FastWAM 真机动态抓取结果也不是其它模型的真机验证。
