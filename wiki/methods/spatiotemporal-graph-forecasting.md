---
type: method
tags: [time-series, forecasting, graph-neural-network, transformer]
status: complete
updated: 2026-12-07
summary: "选择谁和谁传递信息、历史窗口如何编码，以及预测结果用什么切分和基线验证。区分跨节点关联、跨时间依赖和外部因素。"
original:
  - ../../sources/papers/thgnn-equity-correlations.md
  - ../../sources/papers/deep-learning-time-series-forecasting-review.md
related:
  - ../queries/spatiotemporal-graph-forecasting-selection.md
  - ../concepts/transformer.md
  - ../entities/paper-st-hgt-renewable-energy-forecasting.md
  - ../entities/paper-physics-guided-track-slab-fatigue.md
  - ../entities/paper-thgnn-equity-correlations.md
  - ../entities/paper-deep-learning-time-series-forecasting-review.md
  - ../entities/paper-cloud-stgnn-transformer-traffic.md
  - ../entities/paper-gentrap-5g-rlf.md
---

# 时空图预测建模（Spatiotemporal Graph Forecasting）

## 一句话定义

在预测未来时，同时建模同一个节点的时间变化和不同节点之间的信息传递。图决定信息从哪里来，时间模型决定哪些历史片段值得用。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| GNN | Graph Neural Network | 按节点或边汇总跨实体信息 |
| GAT | Graph Attention Network | 给邻居消息分配不同权重 |
| TCN | Temporal Convolutional Network | 对时间轴施加卷积 |
| OOS | Out of Sample | 测试样本不用于拟合模型或建图参数 |

## 为什么重要

道路线网的边可来自物理连通，股票对的边可来自历史统计，故障预测还要面对节点数与正例比例改变。模型相似，并不意味着边的含义、预测难度和可迁移性相同。

## 主要技术路线

- **先空间后时间：** 每帧在路网上聚合交通观测，再用时序编码器读取演化。
- **先时间后空间：** 先把节点历史压成特征，再在历史相关图里传播，例如股票对相关性残差预测。
- **异构或双路融合：** 不同来源本来就不是同一种节点或同一尺度，例如用图编码材料微结构、用时序模型解析应力谱，再融合预测。

## 核心原理

```mermaid
flowchart LR
  X["历史序列与可用外生变量"] --> T["按可用时点做时间编码"]
  G["物理邻接或训练窗统计关系"] --> S["图聚合"]
  T --> S
  S --> H["逐步预测或故障判别"]
  H --> V["按时段、站点及目标时距验收"]
```

图示为可选择的先时间后空间链路；先空间后时间和双路融合也成立。边可以表达地理或历史相关性，不能仅凭可视化权重解释因果。

## 工程实践

1. 先锁死预测发出时点、目标时距与可用变量；统计图的参数只用训练段估计。
2. 同步评估持久基线、时间模型、只用图的可比方案和完整模型。多步预测分别汇报每个时距，事件类任务另报误报率和告警提前量。
3. 跨时间划分留出标签覆盖的间隔；如声称支持新节点，另做站点、设备、地区或拓扑留出。
4. 工程验收区分模型前向时间、端到端更新时间和决策结果；相关预测模型不是局部安全控制器。

## 局限与风险

图边错误、传感器不同步、未见拓扑与分布漂移可能使验证分数高估上线表现。故障类问题的类别不均衡需另行校准阈值。论文表格中的数字只在相同口径下比较。

## 关联页面

- [时空图预测建模架构选型与防泄漏验收指南](../queries/spatiotemporal-graph-forecasting-selection.md)：按图边语义、时间–空间耦合顺序与防泄漏基线对照三条路线。
- [ST-HGT：可再生能源预测的时空混合图 Transformer](../entities/paper-st-hgt-renewable-energy-forecasting.md)：用距离和相关性的站点图、图注意力和四个并行时序专家预测次日风电与光伏发电量。
- [物理引导 GNN–Transformer：高铁混凝土轨道板多尺度疲劳寿命](../entities/paper-physics-guided-track-slab-fatigue.md)：用混凝土孔隙结构图和车轨耦合应力时序同时估计轨道板寿命、损伤扩展和残余强度。
- [混合 Transformer 与图神经网络预测股票相关性](../entities/paper-thgnn-equity-correlations.md)：估计未来十日股票对的相关性，并把历史相关性作为基线，在 Fisher z 空间预测修正量。
- [基于深度学习的时间序列预测模型综述](../entities/paper-deep-learning-time-series-forecasting-review.md)：按输入的时间结构、变量关系和计算约束梳理 CNN、循环网络、Transformer、GNN 与混合模型的适用条件。
- [基于云端的时空 GNN–Transformer 交通预测](../entities/paper-cloud-stgnn-transformer-traffic.md)：在道路有向图上聚合空间信号，以 Transformer 建模时间，再加入天气、节假日和事故等上下文预测流量。
- [GenTrap：基于 GNN–Transformer 的 5G 无线链路故障预测](../entities/paper-gentrap-5g-rlf.md)：将链路 KPI 与附近气象站组合，按候选站聚合时间特征，并预测次日链路故障。
- [Transformer](../concepts/transformer.md)：注意力是时间或变量的编码机制，不等于图边或预测目标。

## 参考来源

- [THGNN 原文核对记录](../../sources/papers/thgnn-equity-correlations.md)
- [深度学习时序预测综述原文核对记录](../../sources/papers/deep-learning-time-series-forecasting-review.md)

## 推荐继续阅读

先用综述选出候选时间模型，再沿上述论文分别核对路网图、相关图、气象关联和多尺度融合四种建模假设。
