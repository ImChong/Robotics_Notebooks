---
type: entity
project_id: gnn-transformer-escalator-anomaly
tags: [paper, time-series, forecasting, transformer]
status: complete
updated: 2026-12-10
venue: "CSAE 2025"
summary: "论文题名把 GNN–Transformer 用于地铁扶梯传感器时序异常检测；具体结构与结果待全文核验。"
original: ../../sources/papers/gnn-transformer-escalator-anomaly.md
sources:
  - ../../sources/papers/gnn-transformer-escalator-anomaly.md
related:
  - ../methods/robot-sensor-integration.md
  - ../methods/robot-state-estimation-workflow.md
doi: 10.1145/3772886.3772893
---

# 地铁扶梯传感器时序异常检测（GNN-Transformer: An anomaly detection method for escalator sensor time-series data in metro station）

Ziqi Wang、Hao Zhang、Huaxuan Li；CSAE 2025，Article 6。[主来源](https://dl.acm.org/doi/10.1145/3772886.3772893)

## 一句话定义

论文题名把 GNN–Transformer 用于地铁扶梯传感器时序异常检测；具体结构与结果待全文核验。

## 英文缩写速查

| 缩写 | 英文名 | 用途 |
|---|---|---|
| GNN | Graph Neural Network | 用图表示变量或实体间的联系 |
| Transformer | Transformer | 用注意力对时序或上下文编码 |

## 为什么重要

这个条目用于比较时间历史与变量关系分别怎样进入模型。机器人系统借鉴这类方法时，应先核对观测时点、变量邻接以及预测目标，不能直接外推原领域的分数。

## 核心原理与方法

题名仅确认任务和模型族。还不能确认哪些传感器参与、如何建图和融合同步时序，以及采用分类、重建还是预测残差。下图只是已确认的主题，不是实现流程。

图只表示已核实的内容，不把未知细节补成实现。

```mermaid
flowchart LR
  N0["地铁扶梯传感器时序"] --> N1
  N1["题名所述 GNN–Transformer"] --> N2
  N2["异常检测"]
```

## 工程实践

如用该思路评估工况，宜按设备和时间隔离数据，分列事件召回率与单位时间误报数；这是建议，不是本文已核实的做法。

### 源码运行时序图

**不适用**：主参考资料受付费墙或访问限制无法获取完整全文/源码入口，暂未核实公开可运行代码。

## 评测与对比

尚无法核验数据规模、设备划分、指标与对照，不记录推测数字。

## 结论

目前仅收录已核实的来源和可见内容；在全文核验前保留草稿。

## 局限与风险

需要作者稿或出版方 PDF 才能补齐方法、实验及复现入口。现有出版元数据不可替代全文。

## 关联页面

- [《机器人传感器集成》](../methods/robot-sensor-integration.md)：对齐传感输入、时间戳与缺失值；不把下游预测当作传感器融合本身。
- [《机器人状态估计流程》](../methods/robot-state-estimation-workflow.md)：对照跨传感器数据质量与评估切分；状态估计和未来预测是不同目标。

## 参考来源

- [原文及核对记录](../../sources/papers/gnn-transformer-escalator-anomaly.md)
- [主来源](https://dl.acm.org/doi/10.1145/3772886.3772893) · [ACM PDF 入口](https://dl.acm.org/doi/pdf/10.1145/3772886.3772893) · [会议论文目录](https://emrouznejad.com/ali/csae2025/) · [Crossref 出版方元数据](https://api.crossref.org/works/10.1145/3772886.3772893)

## 推荐继续阅读

先核查原文的数据切分和预测窗口，再对照[《机器人传感器集成》](../methods/robot-sensor-integration.md)设计目标领域的复验。
