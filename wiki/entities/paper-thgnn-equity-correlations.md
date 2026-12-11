---
type: entity
tags: [paper, time-series, forecasting, transformer]
status: complete
project_id: thgnn-equity-correlations
arxiv: "2601.04602"
code: "https://github.com/flywiththetide/Forecasting-Equity-Correlations-with-Hybrid-Transformer-Graph-Neural-Network"
updated: 2026-12-11
summary: "估计未来十日股票对的相关性，并把历史相关性作为基线，在 Fisher z 空间预测修正量。"
original:
  - ../../sources/papers/thgnn-equity-correlations.md
sources:
  - ../../sources/papers/thgnn-equity-correlations.md
related:
  - ../methods/spatiotemporal-graph-forecasting.md
  - ../queries/spatiotemporal-graph-forecasting-selection.md
  - ../methods/bc-with-transformer.md
---

# 混合 Transformer 与图神经网络预测股票相关性（Forecasting Equity Correlations with Hybrid Transformer Graph Neural Network）

Jack Fanshawe、Rumi Masih、Alexander Cameron；arXiv v1（2026-01-08）。[主来源](https://arxiv.org/html/2601.04602v1)

## 一句话定义

估计未来十日股票对的相关性，并把历史相关性作为基线，在 Fisher z 空间预测修正量。

## 英文缩写速查

| 缩写 | 英文名 | 用途 |
|---|---|---|
| GNN | Graph Neural Network | 用图表示变量或实体间的联系 |
| Transformer | Transformer | 用注意力对时序或上下文编码 |
| MAE / R² | Mean Absolute Error / Coefficient of Determination | 分别表示误差量级和拟合解释度，不能互换 |

## 为什么重要

这个条目用于比较时间历史与变量关系分别怎样进入模型。机器人系统借鉴这类方法时，应先核对观测时点、变量邻接以及预测目标，不能直接外推原领域的分数。

## 核心原理与方法

论文用 30 日特征窗和 37 项特征，数据来自 WRDS 的 CRSP/Compustat 与 FRED；每只股票做时间 Transformer 编码，再在带符号的滚动相关稀疏图上用边感知图注意力聚合，按关系预测残差，加回过去 20 日相关性的 Fisher z 值。

图为论文的主要数据与决策流程。

```mermaid
flowchart LR
  N0["每只股票的历史窗"] --> N1
  N1["时间 Transformer"] --> N2
  N2["带符号相关图与图注意力"] --> N3
  N3["关系残差加回历史基线"]
```

## 工程实践

在训练和测试之间按预测窗留隔离区，检查跨窗口标签泄漏和随市场阶段变化的误差。

### 公开仓库演示调用链

以下时序是静态源码核对，未运行模型或复现实验。

### 源码运行时序图

```mermaid
sequenceDiagram
  入口->>数据: 拉取 yfinance、按共同日期对齐
  数据->>训练: GraphDataset 按时间拆为 80/20
  训练->>输出: 训练 THGNN，验证时加回 base_z 并写指标图表
```

## 评测与对比

表 1 的 2019–2024 样本外对照中，持久基线到 THGNN 的 MAE 从 0.3071 到 0.2302，RMSE 从 0.3852 到 0.2940，Pearson 从 0.310 到 0.778。

## 局限与风险

股票对与重叠窗口不是相互独立的样本；压力时期误差仍会上升。预测误差不等于交易收益。演示用 yfinance，而非论文数据，未核实根目录许可证或运行重现实验。 演示用 30 日窗口计算基础相关，且训练末端的预测标签可跨到验证起始日期；这两点是演示代码的口径，不归因于论文。

## 结论

估计未来十日股票对的相关性，并把历史相关性作为基线，在 Fisher z 空间预测修正量。 实验结论只适用于上面列出的数据和评估条件。

## 关联页面

- [《时空图预测建模》](../methods/spatiotemporal-graph-forecasting.md)：对比节点建图、时间窗口、外部特征和样本外验证。
- [《时空图预测建模架构选型与防泄漏验收指南》](../queries/spatiotemporal-graph-forecasting-selection.md)：对照先时间后空间路线与重叠窗口隔离（Purge/Embargo）验收。
- [《基于 Transformer 的行为克隆》](../methods/bc-with-transformer.md)：仅比较历史窗口的注意力编码，不将监督预测等同于策略学习。

## 参考来源

- [原文及核对记录](../../sources/papers/thgnn-equity-correlations.md)
- [主来源](https://arxiv.org/html/2601.04602v1) · [PDF](https://arxiv.org/pdf/2601.04602v1) · [代码固定版本](https://github.com/flywiththetide/Forecasting-Equity-Correlations-with-Hybrid-Transformer-Graph-Neural-Network/tree/2e35b90488b61a5d45e34c1f8ef042fda182caaa)

## 推荐继续阅读

先核查原文的数据切分和预测窗口，再对照[《时空图预测建模》](../methods/spatiotemporal-graph-forecasting.md)设计目标领域的复验。
