---
type: entity
tags: [paper, time-series, forecasting, transformer]
status: complete
project_id: deep-learning-time-series-forecasting-review
doi: "10.1109/ACCESS.2025.3602791"
venue: "IEEE Access 13:153696–153712 (2025)"
updated: 2026-12-10
summary: "按输入的时间结构、变量关系和计算约束梳理 CNN、循环网络、Transformer、GNN 与混合模型的适用条件。"
original: ../../sources/papers/deep-learning-time-series-forecasting-review.md
sources:
  - ../../sources/papers/deep-learning-time-series-forecasting-review.md
related:
  - ../methods/spatiotemporal-graph-forecasting.md
  - ../queries/spatiotemporal-graph-forecasting-selection.md
  - ../methods/bc-with-transformer.md
---

# 基于深度学习的时间序列预测模型综述（A Review of Time Series Prediction Models Based on Deep Learning）

Xiqin Ao、Yujie Gong、Aixiang He；IEEE Access 13:153696–153712（2025）。[主来源](https://doi.org/10.1109/ACCESS.2025.3602791)

## 一句话定义

按输入的时间结构、变量关系和计算约束梳理 CNN、循环网络、Transformer、GNN 与混合模型的适用条件。

## 英文缩写速查

| 缩写 | 英文名 | 用途 |
|---|---|---|
| GNN | Graph Neural Network | 用图表示变量或实体间的联系 |
| Transformer | Transformer | 用注意力对时序或上下文编码 |


## 为什么重要

这个条目用于比较时间历史与变量关系分别怎样进入模型。机器人系统借鉴这类方法时，应先核对观测时点、变量邻接以及预测目标，不能直接外推原领域的分数。

## 核心原理与方法

综述分开比较局部时序卷积、递归状态、注意力与图传播。表 6 梳理方法族，表 7 从窗口长短、变量关系、解释性、成本和实时性看选择。

图为论文的主要数据与决策流程。

```mermaid
flowchart LR
  N0["定义预测窗口及变量关系"] --> N1
  N1["对照卷积、递归、注意力或图传播"] --> N2
  N2["在同切分同预算下验证"] --> N3
  N3["核对误差、延迟和内存"]
```

## 源码运行时序图

**不适用**：截至本次核查，未确认该论文公开发布了可独立运行且已检出审计的官方源码仓库（仅论文 PDF/项目页，或所列代码库为空/待发布/尚未检索审计）。

## 工程实践

先固定时间切分、预测步长和数据可用时点，再报短窗／长窗逐步误差、P95 延迟与峰值内存；过滤当前状态不等于预测未来。

## 评测与对比

这是文献整理和定性的选型框架，不是同数据、同拆分和同预测步长下重新训练的排行榜。

## 局限与风险

同属一类的结构和部署预算差异很大，没有一个模型家族在所有窗口和数据集都更好；未核实作者发布统一的可运行实现。

## 结论

按输入的时间结构、变量关系和计算约束梳理 CNN、循环网络、Transformer、GNN 与混合模型的适用条件。 实验结论只适用于上面列出的数据和评估条件。

## 关联页面

- [《时空图预测建模》](../methods/spatiotemporal-graph-forecasting.md)：对比节点建图、时间窗口、外部特征和样本外验证。
- [《时空图预测建模架构选型与防泄漏验收指南》](../queries/spatiotemporal-graph-forecasting-selection.md)：在纯时序基线与三条时空图路线之间做选型与防泄漏核对。
- [《基于 Transformer 的行为克隆》](../methods/bc-with-transformer.md)：仅比较历史窗口的注意力编码，不将监督预测等同于策略学习。

## 参考来源

- [原文及核对记录](../../sources/papers/deep-learning-time-series-forecasting-review.md)
- [主来源](https://doi.org/10.1109/ACCESS.2025.3602791) · [IEEE 原版 PDF](https://ieeexplore.ieee.org/iel8/6287639/6514899/11142246.pdf) · [带 IEEE 页码和 DOI 的全文镜像](https://www.researchgate.net/publication/394994594_A_Review_of_Time_Series_Prediction_Models_Based_on_Deep_Learning)

## 推荐继续阅读

先核查原文的数据切分和预测窗口，再对照[《时空图预测建模》](../methods/spatiotemporal-graph-forecasting.md)设计目标领域的复验。
