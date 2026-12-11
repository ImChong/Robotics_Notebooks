---
type: entity
project_id: physics-guided-track-slab-fatigue
tags: [paper, time-series, forecasting, transformer]
status: complete
updated: 2026-12-10
venue: "Scientific Reports 16:6755 (2026)"
summary: "用混凝土孔隙结构图和车轨耦合应力时序同时估计轨道板寿命、损伤扩展和残余强度。"
original: ../../sources/papers/physics-guided-track-slab-fatigue.md
sources:
  - ../../sources/papers/physics-guided-track-slab-fatigue.md
related:
  - ../methods/spatiotemporal-graph-forecasting.md
  - ../queries/spatiotemporal-graph-forecasting-selection.md
  - ../methods/robot-sensor-integration.md
doi: 10.1038/s41598-026-37173-y
---

# 物理引导 GNN–Transformer：高铁混凝土轨道板多尺度疲劳寿命（Physics-guided GNN-transformer model for multi-scale fatigue life prediction of concrete track slabs in high-speed railways）

Xing Su、Pin Lou、Zihan Zha；Scientific Reports 16:6755（2026）。[主来源](https://www.nature.com/articles/s41598-026-37173-y)

## 一句话定义

用混凝土孔隙结构图和车轨耦合应力时序同时估计轨道板寿命、损伤扩展和残余强度。

## 英文缩写速查

| 缩写 | 英文名 | 用途 |
|---|---|---|
| GNN | Graph Neural Network | 用图表示变量或实体间的联系 |
| Transformer | Transformer | 用注意力对时序或上下文编码 |
| MAE / R² | Mean Absolute Error / Coefficient of Determination | 分别表示误差量级和拟合解释度，不能互换 |

## 为什么重要

这个条目用于比较时间历史与变量关系分别怎样进入模型。机器人系统借鉴这类方法时，应先核对观测时点、变量邻接以及预测目标，不能直接外推原领域的分数。

## 核心原理与方法

GraphSAGE 编码混凝土孔隙微结构图，Transformer 编码车轨耦合仿真给出的随机应力谱；融合后共享 MLP，再分为寿命、损伤扩展速率和残余强度三个预测头。这里的物理引导指输入及先验，不应当作训练中强制满足控制方程。

图为论文的主要数据与决策流程。

```mermaid
flowchart LR
  N0["孔隙结构图与仿真应力谱"] --> N1
  N1["GraphSAGE 与时间 Transformer"] --> N2
  N2["共享特征融合"] --> N3
  N3["寿命／损伤扩展／残余强度"]
```

## 工程实践

对来自同一轨道板的切片或载荷谱按板或工况分组划分；不要把微结构样本随机分割后的分数直接外推到未见线路。

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 评测与对比

作者报告第 150 轮 RMSE 为 0.332、R² 为 0.939。正文把 0.224 称作 MSE，而图轴标示 MAE，这个值也和所列 RMSE 的平方不一致，不按已核实的 MSE 引用。

## 结论

用混凝土孔隙结构图和车轨耦合应力时序同时估计轨道板寿命、损伤扩展和残余强度。 实验结论只适用于上面列出的数据和评估条件。

## 局限与风险

作者报告单样本耗时 0.86 秒，仅是所述实验硬件口径。数据按合理请求提供；未核实有公开官方实现，亦无轨道现场部署证据。

## 关联页面

- [《时空图预测建模》](../methods/spatiotemporal-graph-forecasting.md)：对比节点建图、时间窗口、外部特征和样本外验证。
- [《时空图预测建模架构选型与防泄漏验收指南》](../queries/spatiotemporal-graph-forecasting-selection.md)：定位异构/双路融合路线与按板/工况分组防泄漏划分。
- [《机器人传感器集成》](../methods/robot-sensor-integration.md)：对齐传感输入、时间戳与缺失值；不把下游预测当作传感器融合本身。

## 参考来源

- [原文及核对记录](../../sources/papers/physics-guided-track-slab-fatigue.md)
- [主来源](https://www.nature.com/articles/s41598-026-37173-y) · [PDF](https://www.nature.com/articles/s41598-026-37173-y.pdf)

## 推荐继续阅读

先核查原文的数据切分和预测窗口，再对照[《时空图预测建模》](../methods/spatiotemporal-graph-forecasting.md)设计目标领域的复验。
