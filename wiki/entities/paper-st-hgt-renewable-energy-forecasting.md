---
type: entity
tags: [paper, time-series, forecasting, transformer]
status: complete
project_id: st-hgt-renewable-energy-forecasting
doi: "10.35833/MPCE.2025.000504"
venue: "Journal of Modern Power Systems and Clean Energy 14(4):1348–1360 (2026)"
updated: 2026-12-07
summary: "用距离和相关性的站点图、图注意力和四个并行时序专家预测次日风电与光伏发电量。"
original:
  - ../../sources/papers/st-hgt-renewable-energy-forecasting.md
sources:
  - ../../sources/papers/st-hgt-renewable-energy-forecasting.md
related:
  - ../methods/spatiotemporal-graph-forecasting.md
  - ../queries/spatiotemporal-graph-forecasting-selection.md
  - ../methods/robot-sensor-integration.md
---

# ST-HGT：可再生能源预测的时空混合图 Transformer（Spatio-Temporal Hybrid Graph-Transformer Model for High-Fidelity Renewable Energy Forecasting）

Muhammad Ali Iqbal、Junho Ahn、Soo Kyun Kim；Journal of Modern Power Systems and Clean Energy 14(4):1348–1360（2026）。[主来源](https://www.mpce.info/mpce/article/html/202604015)

## 一句话定义

用距离和相关性的站点图、图注意力和四个并行时序专家预测次日风电与光伏发电量。

## 英文缩写速查

| 缩写 | 英文名 | 用途 |
|---|---|---|
| GNN | Graph Neural Network | 用图表示变量或实体间的联系 |
| Transformer | Transformer | 用注意力对时序或上下文编码 |

## 为什么重要

这个条目用于比较时间历史与变量关系分别怎样进入模型。机器人系统借鉴这类方法时，应先核对观测时点、变量邻接以及预测目标，不能直接外推原领域的分数。

## 核心原理与方法

五个风场、四个光伏场与四个气象站构图，边由地理距离和历史相关性组成。GAT 提供站点上下文，TCN、N-BEATS、Transformer 与 Informer 作为并行时间模块，各输出经注意力融合。基于济州岛 2020–2023 日级数据，风电输入 7 日、光伏 4 日，预测下一日发电量；两类资源分别训练，不共享权重。

图为论文的主要数据与决策流程。

```mermaid
flowchart LR
  N0["日级气象与风光发电观测"] --> N1
  N1["距离与历史相关图上的 GAT"] --> N2
  N2["四路时序专家与注意力融合"] --> N3
  N3["次日发电量和预测区间"]
```

## 工程实践

评估时按季节和时间切分，并固定哪些气象变量在发出预测时已经可得；离线精度与电网运行效果分开验收。

### 源码运行时序图

**不适用**：硬件产品或商业传感系统，公开资料中未提供开源控制固件、SDK 或可运行算法仓库。

## 评测与对比

表 III 风电完整模型 RMSE 为 853 kWh、R² 为 0.99；去掉 GAT 后 R² 为 0.90。表 VI–VII 光伏完整模型 RMSE 21.71 kWh、R² 0.999，Informer 基线 RMSE 527.64 kWh。表 VIII–XI 还按站点和条件报告预测区间覆盖率与宽度。

## 局限与风险

日级同区域评估不能证明小时级或跨电网迁移；作者说明站点小时级电量没有公开。主表中不使用空间图的基线按站点训练，和模型使用跨站信息不是同输入范围的架构消融。未核实官方实现或电网实装。

## 结论

用距离和相关性的站点图、图注意力和四个并行时序专家预测次日风电与光伏发电量。 实验结论只适用于上面列出的数据和评估条件。

## 关联页面

- [《时空图预测建模》](../methods/spatiotemporal-graph-forecasting.md)：对比节点建图、时间窗口、外部特征和样本外验证。
- [《时空图预测建模架构选型与防泄漏验收指南》](../queries/spatiotemporal-graph-forecasting-selection.md)：对照先空间后时间路线与单站非图基线的消融边界。
- [《机器人传感器集成》](../methods/robot-sensor-integration.md)：对齐传感输入、时间戳与缺失值；不把下游预测当作传感器融合本身。

## 参考来源

- [原文及核对记录](../../sources/papers/st-hgt-renewable-energy-forecasting.md)
- [主来源](https://www.mpce.info/mpce/article/html/202604015) · [期刊站](https://www.mpce.info/mpce/home) · [IEEE PDF 入口](https://ieeexplore.ieee.org/iel8/8685265/8816648/11434871.pdf) · [期刊文章记录](https://www.mpce.info/mpce/article/abstract/202604015)

## 推荐继续阅读

先核查原文的数据切分和预测窗口，再对照[《时空图预测建模》](../methods/spatiotemporal-graph-forecasting.md)设计目标领域的复验。
