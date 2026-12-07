---
type: entity
tags: [paper, time-series, forecasting, transformer]
status: draft
project_id: pm25-gnn-transformer
doi: "10.1016/j.envsoft.2025.106501"
venue: "Environmental Modelling & Software 191:106501 (2025)"
updated: 2026-12-07
summary: "先用相位同步筛选邻近城市，再通过 GNN 和 Transformer 预测目标城市 PM2.5。"
original:
  - ../../sources/papers/pm25-gnn-transformer.md
sources:
  - ../../sources/papers/pm25-gnn-transformer.md
related:
  - ../methods/robot-sensor-integration.md
  - ../methods/robot-state-estimation-workflow.md
---

# 利用时空相关性的 GNN–Transformer 城市 PM2.5 预测（A graph neural network and Transformer-based model for PM2.5 prediction through spatiotemporal correlation）

Yao Ye、Yong Cao、Yibo Dong、Hua Yan；Environmental Modelling & Software 191:106501（2025）。[主来源](https://www.sciencedirect.com/science/article/pii/S1364815225001859)

## 一句话定义

先用相位同步筛选邻近城市，再通过 GNN 和 Transformer 预测目标城市 PM2.5。

## 英文缩写速查

| 缩写 | 英文名 | 用途 |
|---|---|---|
| GNN | Graph Neural Network | 用图表示变量或实体间的联系 |
| Transformer | Transformer | 用注意力对时序或上下文编码 |
| MAE / R² | Mean Absolute Error / Coefficient of Determination | 分别表示误差量级和拟合解释度，不能互换 |

## 为什么重要

这个条目用于比较时间历史与变量关系分别怎样进入模型。机器人系统借鉴这类方法时，应先核对观测时点、变量邻接以及预测目标，不能直接外推原领域的分数。

## 核心原理与方法

作者使用瞬时相位同步筛选周边城市，GNN 提取空间影响（SIM），再由 Transformer 时空预测模块（SPM）建模。细节以待取得的全文为准。

图只表示已核实的内容，不把未知细节补成实现。

```mermaid
flowchart LR
  N0["历史 PM2.5 浓度"] --> N1
  N1["相位同步筛邻城"] --> N2
  N2["GNN 空间影响与 Transformer 时空预测"] --> N3
  N3["目标城市多时距浓度"]
```

## 工程实践

建议只在训练窗口选城市和拟合图，再分区域、时距与污染等级测试。

## 评测与对比

摘要报告华北平原及长江中下游实验，3 小时 MAE 为 6.35、R² 为 0.97；24 小时为 18.66、0.76。尚未核对这些数值的聚合和切分细节。

## 局限与风险

城市序列相关性不等于可归因的污染传输，未核实正式开源代码或阈值评测设置。

## 结论

目前仅收录已核实的来源和可见内容；在全文核验前保留草稿。

## 关联页面

- [《机器人传感器集成》](../methods/robot-sensor-integration.md)：对齐传感输入、时间戳与缺失值；不把下游预测当作传感器融合本身。
- [《机器人状态估计流程》](../methods/robot-state-estimation-workflow.md)：对照跨传感器数据质量与评估切分；状态估计和未来预测是不同目标。

## 参考来源

- [原文及核对记录](../../sources/papers/pm25-gnn-transformer.md)
- [主来源](https://www.sciencedirect.com/science/article/pii/S1364815225001859) · [作者预印本入口](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4979506)

## 推荐继续阅读

先核查原文的数据切分和预测窗口，再对照[《机器人传感器集成》](../methods/robot-sensor-integration.md)设计目标领域的复验。
