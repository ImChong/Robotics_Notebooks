---
type: query
tags: [time-series, forecasting, graph-neural-network, transformer, method-selection]
status: complete
updated: 2026-12-07
summary: "时空图预测建模的架构选型与防泄漏验收指南：围绕图边来源、时间–空间耦合顺序、基线对照与机器人传感预测迁移边界，综合对比先空间后时间、先时间后空间与异构双路融合三条路线。"
original:
  - ../../sources/papers/thgnn-equity-correlations.md
  - ../../sources/papers/deep-learning-time-series-forecasting-review.md
  - ../../sources/papers/st-hgt-renewable-energy-forecasting.md
  - ../../sources/papers/physics-guided-track-slab-fatigue.md
  - ../../sources/papers/cloud-stgnn-transformer-traffic.md
  - ../../sources/papers/gentrap-5g-rlf.md
sources:
  - ../../sources/papers/thgnn-equity-correlations.md
  - ../../sources/papers/deep-learning-time-series-forecasting-review.md
  - ../../sources/papers/st-hgt-renewable-energy-forecasting.md
  - ../../sources/papers/physics-guided-track-slab-fatigue.md
  - ../../sources/papers/cloud-stgnn-transformer-traffic.md
  - ../../sources/papers/gentrap-5g-rlf.md
related:
  - ../methods/spatiotemporal-graph-forecasting.md
  - ../concepts/graph-neural-network.md
  - ../concepts/transformer.md
  - ../comparisons/rnn-cnn-transformer-mamba.md
  - ../overview/ai-architecture-map.md
  - ../methods/robot-sensor-integration.md
  - ../methods/robot-state-estimation-workflow.md
  - ../entities/paper-deep-learning-time-series-forecasting-review.md
  - ../entities/paper-st-hgt-renewable-energy-forecasting.md
  - ../entities/paper-physics-guided-track-slab-fatigue.md
  - ../entities/paper-thgnn-equity-correlations.md
  - ../entities/paper-cloud-stgnn-transformer-traffic.md
  - ../entities/paper-gentrap-5g-rlf.md
---

# Query：时空图预测建模怎么选架构与防泄漏验收？

> **Query 产物**：本页由以下问题触发：「面对多节点时序预测或跨传感故障预警任务，何时该用 GNN + 时序模型、图边怎么建、先空间后时间还是先时间后空间、与纯时序或持久基线怎么公平对照，迁移到机器人传感与状态估计时边界在哪？」
> 综合来源：[时空图预测建模](../methods/spatiotemporal-graph-forecasting.md)、[基于深度学习的时间序列预测模型综述](../entities/paper-deep-learning-time-series-forecasting-review.md)、[ST-HGT](../entities/paper-st-hgt-renewable-energy-forecasting.md)、[物理引导 GNN–Transformer](../entities/paper-physics-guided-track-slab-fatigue.md)、[THGNN](../entities/paper-thgnn-equity-correlations.md)、[基于云端的时空 GNN–Transformer 交通预测](../entities/paper-cloud-stgnn-transformer-traffic.md)、[GenTrap](../entities/paper-gentrap-5g-rlf.md)、[GNN](../concepts/graph-neural-network.md)。

## 一句话总结

**先把问题拆成「谁和谁传信息（图边语义）」与「历史窗口怎么编码（时序骨干）」，再按数据模态与拓扑变化选择耦合顺序**：固定物理拓扑的多节点序列优先「先空间后时间」，基于历史相关性预测关系残差的序列适合「先时间后空间」，不同尺度或异构输入（微结构图 + 应力谱、或主链路 + 邻近气象站）走「异构/双路融合」；任何路线在验证前都必须锁死预测发出时点与可比基线，不把统计相关图当因果控制模型。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| GNN | Graph Neural Network | 按节点或边汇总跨实体邻域信息 |
| GAT | Graph Attention Network | 在图边上按注意力加权聚合邻居特征 |
| TCN | Temporal Convolutional Network | 沿时间轴施加因果或空洞卷积 |
| OOS | Out of Sample | 测试样本与建图参数均不参与训练拟合 |
| MAE / R² | Mean Absolute Error / Coefficient of Determination | 分别度量误差绝对量级与方差解释度，不可互换 |

## 选型决策树

按 [AI 架构地图](../overview/ai-architecture-map.md) 与 [基于深度学习的时间序列预测模型综述](../entities/paper-deep-learning-time-series-forecasting-review.md) 的选型原则，先核对变量关系、窗口长短与计算预算，再决定是否引入图传播：

```mermaid
flowchart TD
  S["多变量时序预测或故障预警任务"] --> Q1{"节点间存在真实物理拓扑或可变邻接关系?"}
  Q1 -->|否或拓扑固定且变量少| B["优先纯时间基线: 持久基线 / TCN / GRU / Transformer<br/>不强行加图分支"]
  Q1 -->|是| Q2{"图节点和时序输入是否为同构观测?"}
  Q2 -->|异构或不同尺度| H["异构 / 双路融合<br/>如结构图 + 应力谱, 或主链路 + 候选外部站"]
  Q2 -->|同构多节点序列| Q3{"重点是每帧路网传播, 还是先压历史再算关系残差?"}
  Q3 -->|物理路网 / 地理站点传播| ST["先空间后时间<br/>先图聚合站点信号, 再接时序编码器"]
  Q3 -->|统计相关图 / 关系残差预测| TS["先时间后空间<br/>先时间编码各节点窗口, 再在训练窗相关图上聚合"]
  B --> CHK["统一验收: 锁死可用时点 -> 设隔离间隙 -> 同口径消融 -> 分报端到端延迟"]
  ST --> CHK
  TS --> CHK
  H --> CHK
```

## 三条技术路线与代表案例对比

下表汇总库内已通读核对的三条耦合路线及对应文献口径（不同数据集、划分与指标不可跨行直接比较）：

| 路线 | 耦合方式与图边来源 | 代表案例 | 已核对实证口径与适用条件 | 主要局限与读数注意 |
|---|---|---|---|---|
| **先空间后时间** | 每帧先沿物理邻接或距离/相关性站点图聚合空间特征，再做时序建模与外生上下文融合 | [云端时空 GNN–Transformer 交通预测](../entities/paper-cloud-stgnn-transformer-traffic.md)；[ST-HGT](../entities/paper-st-hgt-renewable-energy-forecasting.md) | 交通预测表 1 报告混合模型 MAE/RMSE/R² 为 10.53/17.92/0.90（Transformer 对照 12.72/20.16/0.86）；ST-HGT 济州岛日级风电表 III 完整模型 RMSE 853 kWh、R² 0.99（去 GAT 后 R² 0.90） | 交通实验未完整披露城市与预测步长切分；ST-HGT 主表中非图基线按单站训练，与跨站图模型并非同输入范围的纯架构消融 |
| **先时间后空间** | 先用时间编码器压缩单节点历史窗口，再在带符号历史相关图上做边感知图注意力并预测残差 | [THGNN](../entities/paper-thgnn-equity-correlations.md) | 2019–2024 OOS 对照表 1：持久基线到 THGNN 的 MAE 由 0.3071 降至 0.2302，RMSE 由 0.3852 降至 0.2940，Pearson 由 0.310 升至 0.778 | 股票对与重叠 10 日预测窗口不独立；公开演示代码用 `yfinance` 且训练末端标签可跨到验证起点，不能归因于论文正文 |
| **异构或双路融合** | 对非同构或跨尺度源分别编码（如孔隙微结构图 vs 车轨应力谱；链路 KPI vs 候选气象站配对），再融合输出 | [物理引导 GNN–Transformer](../entities/paper-physics-guided-track-slab-fatigue.md)；[GenTrap](../entities/paper-gentrap-5g-rlf.md) | 轨道板疲劳第 150 轮报告 RMSE 0.332、R² 0.939；GenTrap 在 Turkcell 260 万 KPI 点上定稿最佳 F1 为乡村 0.93 / 城市 0.79（早期预印本跨拓扑设定平均 F1 0.70 对 LSTM+ 0.63） | 轨道板正文 MSE 数值与图轴 MAE 存在口径不一致；GenTrap 原论文代码入口 HTTP 410，且最佳划分不代表换运营商或隔离新站点表现 |

**纯时序选型基线参考**：[基于深度学习的时间序列预测模型综述](../entities/paper-deep-learning-time-series-forecasting-review.md) 的表 6–7 指出，不同模型家族在窗口长短、变量依赖、可解释性与实时计算开销上各有取舍，没有单一架构在所有窗口与数据集占优；同样在机器人控制侧，[机器人策略骨干选型对比](../comparisons/rnn-cnn-transformer-mamba.md) 建议先以结构简单的局部基线定位瓶颈，再决定是否增加复杂序列或图模块。

## 工程验收与防泄漏核对清单

依据 [时空图预测建模](../methods/spatiotemporal-graph-forecasting.md) 与上述案例的工程边界，上线或跨领域验证前按四步逐项验收：

1. **锁定预测发出时点与特征可用性**：确认哪些外生变量（如气象、日程、邻站观测）在发出预测时刻真正可得；统计相关图与归一化参数只允许使用训练窗数据估计，严禁混入未来标签。
2. **留出标签覆盖的隔离间隔（Purge / Embargo）**：若预测步长或滚动窗口跨越多天/多步（如 10 日相关性或次日故障告警），训练集末尾与测试集起点之间必须留出不小于预测窗长度的隔离区；若宣称支持新节点/未见设备，另做站点、设备、板件或拓扑级留出划分。
3. **同输入范围基线对照**：必须同步汇报四组对照——持久/历史基线、纯时间模型、只用图的对照方案与完整时空图模型；多步预测分时距报误差，稀疏事件类故障预测额外分报类别比例、误报率与告警提前量。
4. **分开统计模型前向时间与端到端链路延迟**：云端排队、传感器迟到与缺测回退往往决定实际可用性；在机器人类比中，应先通过[机器人传感器接口与集成](../methods/robot-sensor-integration.md)对齐时间戳、单位与坐标，再由[机器人状态估计与定位](../methods/robot-state-estimation-workflow.md)检验估计连续性，避免把下游预测残差混作当前状态估计。

## 局限与风险（含机器人系统迁移边界）

- **图边相关不等于物理因果**：历史相关边或图注意力权重只反映训练窗统计关联，分布漂移或故障工况突变时仍会退化，不能直接充当局部安全控制器。
- **跨领域分数不可直接外推到机器人真机**：电网、交通、无线链路与材料疲劳数据在采样率、缺失模式和闭环耦合上与机器人不同；跨领域指标仅用于比较「时间窗口 + 关系建模 + 防泄漏验证」的做法。
- **固定运动学拓扑未必需要 GNN**：如 [GNN 概念页](../concepts/graph-neural-network.md) 与 [AI 架构地图](../overview/ai-architecture-map.md) 所述，对于固定关节树的常规全身策略，MLP 加结构化本体观测通常比 GNN 更快且更稳定；只有当接触关系、物体图或多智能体拓扑可变时，图结构归纳偏置才更具优势。

## 关联页面

- [时空图预测建模](../methods/spatiotemporal-graph-forecasting.md) — 方法定义、三种耦合路线与验证主流程
- [GNN（图神经网络）](../concepts/graph-neural-network.md) — 邻域聚合归纳偏置、过平滑与构图开销边界
- [Transformer](../concepts/transformer.md) — 时序注意力编码机制与长程依赖开销
- [机器人策略骨干选型对比](../comparisons/rnn-cnn-transformer-mamba.md) — 序列骨干（RNN/TCN/Transformer/Mamba）对比与选型参考
- [AI 架构地图](../overview/ai-architecture-map.md) — 前馈、空间、序列、生成、图与决策六支函数族总览
- [机器人传感器接口与集成](../methods/robot-sensor-integration.md) — 传感输入的时间戳、坐标与缺失值前置对齐
- [机器人状态估计与定位](../methods/robot-state-estimation-workflow.md) — 滤波/图优化状态估计与下游预测目标的边界区分
- [基于深度学习的时间序列预测模型综述](../entities/paper-deep-learning-time-series-forecasting-review.md) — CNN/RNN/Transformer/GNN 适用条件定性综述
- [ST-HGT](../entities/paper-st-hgt-renewable-energy-forecasting.md) · [物理引导 GNN–Transformer](../entities/paper-physics-guided-track-slab-fatigue.md) · [THGNN](../entities/paper-thgnn-equity-correlations.md) · [云端时空 GNN–Transformer 交通预测](../entities/paper-cloud-stgnn-transformer-traffic.md) · [GenTrap](../entities/paper-gentrap-5g-rlf.md) — 三条路线的已通读实证节点

## 参考来源

- [THGNN 原文核对记录](../../sources/papers/thgnn-equity-correlations.md)
- [基于深度学习的时间序列预测模型综述原文核对记录](../../sources/papers/deep-learning-time-series-forecasting-review.md)
- [ST-HGT 原文核对记录](../../sources/papers/st-hgt-renewable-energy-forecasting.md)
- [物理引导 GNN–Transformer 原文核对记录](../../sources/papers/physics-guided-track-slab-fatigue.md)
- [云端时空 GNN–Transformer 交通预测原文核对记录](../../sources/papers/cloud-stgnn-transformer-traffic.md)
- [GenTrap 原文核对记录](../../sources/papers/gentrap-5g-rlf.md)

## 推荐继续阅读

- 先以[基于深度学习的时间序列预测模型综述](../entities/paper-deep-learning-time-series-forecasting-review.md)确定纯时序候选骨干，再对照 [ST-HGT](../entities/paper-st-hgt-renewable-energy-forecasting.md) 与 [THGNN](../entities/paper-thgnn-equity-correlations.md) 核查站点图与统计相关图的样本外划分设计。
