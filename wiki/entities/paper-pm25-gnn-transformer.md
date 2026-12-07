---
type: entity
tags: [paper, time-series, forecasting, transformer]
status: complete
project_id: pm25-gnn-transformer
doi: "10.1016/j.envsoft.2025.106501"
venue: "Environmental Modelling & Software"
code: "https://github.com/1363285316/GNN-Transformer"
updated: 2026-12-07
summary: "先用相位同步筛选邻近城市，再通过 GNN 和 Transformer 预测目标城市 PM2.5。"
original:
  - ../../sources/papers/pm25-gnn-transformer.md
sources:
  - ../../sources/papers/pm25-gnn-transformer.md
  - ../../sources/repos/pm25-gnn-transformer.md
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

作者稿第 2 节用 Hilbert 变换得到瞬时相位，按同步次数筛选候选城市；再用结合地理与风场特征的 GNN 得到空间表示，由 Transformer 时空预测模块结合历史估计目标城市未来浓度。邻域相关性用于预测，不代表污染来源已识别。

```mermaid
flowchart LR
  H["候选城市 PM2.5 历史"] --> I["瞬时相位同步筛选"]
  I --> G["GNN 空间影响建模"]
  M["风场与城市地理"] --> G
  G --> T["Transformer 时空预测"]
  T --> P["目标城市多时距浓度"]
```

## 源码运行时序图

按作者仓库固定提交核对。数据已预选为 10 城市；当前入口中未见从 40 城市执行 IPS 选择的步骤。

```mermaid
sequenceDiagram
  participant C as main.py
  participant E as Exp_Start
  participant D as Dataset_Custom
  participant G as Graph 和 Wind.npy
  participant M as Gnn_Transformer
  participant R as utils.metrics
  C->>E: 导入 Exp_Start
  E->>G: 模块导入时构图并读取全时段风场统计
  C->>E: 构造实验并调用 train
  E->>D: 按时间切分并返回滑窗批次
  E->>M: 训练 GNN 和编码器解码器
  E->>E: 载入最佳检查点
  C->>E: 调用 test
  E->>D: 加载测试批次
  E->>M: 推理
  M-->>E: 目标浓度预测
  E->>R: 反标准化后计算误差并保存
```

## 工程实践

公开代码的 PM2.5 标准化只在训练段拟合，但 `Exp_Start` 构模前读取整份 `Wind.npy` 计算均值和标准差。若评估实际前瞻效果，应在训练段拟合 IPS 和所有尺度，并核实每项气象特征在预测时点是否可取。默认测试只输出 MAE、MSE、RMSE、MAPE、MSPE，不能直接得出论文里的 R² 和超阈告警表。

## 评测与对比

作者稿第 2.1、3.1 节：2015–2018 年、每 3 小时一步、候选 40 城、每城 11,688 条记录，沿时间按 80/10/10 切分；北京阈值实验在同步次数门槛 4,500 时采用相关性最高的 10 城。表 4 的 3 小时 MAE/R² 为 6.35/0.97，24 小时为 18.66/0.76；Transformer 对照为 8.06/0.95 和 24.86/0.53。表 5 在 75 µg/m³ 阈值下，3 小时 CSI/POD/FAR 为 0.79/0.89/0.13，24 小时为 0.54/0.80/0.38。数值来自作者稿，不是重新训练或独立线上评估。

## 局限与风险

图 5 使用了完整 11,688 个时点统计同步性；论文未明确说明最终训练邻域是否重新只在训练段选取。表 2 的空间维度写 20 城，阈值选择后又写了 10 城；公开代码提供预选 10 城输入，不能证明论文各表和五次实验都可用默认参数复现。仓库有 Apache-2.0 许可证文件；底层气象与环境观测数据继续按原来源条款使用。

## 结论

把候选邻域选择与时空模型结合，作者报告在所测各时距的误差下降；划分与选邻两个环节要分开审计。

- 比较无 IPS 与仅训练期 IPS，报告同一测试段上的差值。
- 风场只用推理时可得到的数据，所有归一化统计在训练段冻结。
- 分时距报告回归误差和超阈值误报，不把预警分数当成因果证据。

## 关联页面

- [《机器人传感器集成》](../methods/robot-sensor-integration.md)：对齐传感输入、时间戳与缺失值；不把下游预测当作传感器融合本身。
- [《机器人状态估计流程》](../methods/robot-state-estimation-workflow.md)：对照跨传感器数据质量与评估切分；状态估计和未来预测是不同目标。

## 参考来源

- [论文原文及核对记录](../../sources/papers/pm25-gnn-transformer.md) · [SSRN 作者预印本](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4979506)
- [作者代码与数据核对记录](../../sources/repos/pm25-gnn-transformer.md) · [固定源码](https://github.com/1363285316/GNN-Transformer/tree/747c88390c3c649d13951f38e5b3da5e59bd0cc4)

## 推荐继续阅读

对照作者稿表 2–5 和仓库的 `data/data_loader.py`，再用[《机器人传感器集成》](../methods/robot-sensor-integration.md)设计只保存历史统计的时序复验。
