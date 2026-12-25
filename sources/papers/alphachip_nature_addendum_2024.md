# AlphaChip 2024 Addendum / 2022 Author Correction

- **类型：** 作者原始资料
- **链接：** <https://doi.org/10.1038/s41586-024-08032-5>
- **发布：** 2024-09-26，Nature 634 E10–E11（对应原2021论文）
- **核验日期：** 2026-12-25
- **通读：** 未完成
- **核对范围：** 官方 DOI 和出版方 ResearchGate 预览第一页、Paperity 作者原稿可见部分及表1；Nature PDF 直连 503、官方 HTML 未能取得全文，第二页正文和完整参考文献未核实，故明确标为未完成；另通过期刊索引核对 2022 Author Correction。
- **出版方预览：** <https://www.researchgate.net/publication/384364223_Addendum_A_graph_placement_methodology_for_fast_chip_design>
- **2022 更正：** <https://doi.org/10.1038/s41586-022-04657-6>
## 关键事实与边界

- 2024 公布20个 TPU blocks 预训练 checkpoint；推荐域内用户自己预训练并适配奖励。论文原微调16个 GPU worker，32环境/worker共享10 CPUs。
- hMETIS 聚类后以初始 placement 调整 cluster sizes；RL 不直接看到该初始位置。作者新消融将 UBfactor 设1并移除初始布局，TPU-v6 block 线长5177→5133mm，WNS−0.046→−0.048ns，TNS−2.466→−2.583ns，密度23.830→23.827，拥塞 H/V均0.01%。这只是一项特定block消融，不可宣称所有指标或所有芯片已完全等同。
- 给出 Fig4 密度权重0.1、拥塞权重0的补正，预训练/测试最大 macros 107/131，另宣称生产使用超过500 macros。论文为 sub-10nm，较老节点可能需改 proxy。2022更正明确 circuit_training 代码公开。
- 本材料为同一研究补记，仅作补充核查；未见第二页全文，不能声称 addendum 已通读。

## 知识节点

- [对应独立详情](../../wiki/entities/paper-alphachip.md)
