---
type: entity
tags: [paper, time-series, forecasting, transformer]
status: draft
project_id: transformer-gnn-highway-traffic-forecasting
doi: "10.1504/IJRIS.2026.152190"
venue: "International Journal of Reasoning-based Intelligent Systems 18(9):38–50 (2026)"
updated: 2026-12-07
summary: "将动态道路图和延迟感知的时序模型结合，预测未来 15–60 分钟流量。"
original:
  - ../../sources/papers/transformer-gnn-highway-traffic-forecasting.md
sources:
  - ../../sources/papers/transformer-gnn-highway-traffic-forecasting.md
related:
  - ../methods/robot-sensor-integration.md
  - ../methods/robot-state-estimation-workflow.md
---

# 高速公路短时流量预测的 Transformer–GNN 混合架构（Transformer-GNN hybrid architecture for optimising real-time traffic forecasting on highways）

Hua Cheng、Yupeng Cao、Weiping Li；International Journal of Reasoning-based Intelligent Systems 18(9):38–50（2026）。[主来源](https://www.inderscience.com/info/inarticle.php?artid=152190)

## 一句话定义

将动态道路图和延迟感知的时序模型结合，预测未来 15–60 分钟流量。

## 英文缩写速查

| 缩写 | 英文名 | 用途 |
|---|---|---|
| GNN | Graph Neural Network | 用图表示变量或实体间的联系 |
| Transformer | Transformer | 用注意力对时序或上下文编码 |
| MAE / R² | Mean Absolute Error / Coefficient of Determination | 分别表示误差量级和拟合解释度，不能互换 |

## 为什么重要

这个条目用于比较时间历史与变量关系分别怎样进入模型。机器人系统借鉴这类方法时，应先核对观测时点、变量邻接以及预测目标，不能直接外推原领域的分数。

## 核心原理与方法

从路网历史流量进行动态图注意力聚合，交给延迟感知的时空 Transformer，输出 15、30、45、60 分钟预测。未核实全部模块实现和切分细节。

图只表示已核实的内容，不把未知细节补成实现。

```mermaid
flowchart LR
  N0["路网历史流量"] --> N1
  N1["动态图注意力"] --> N2
  N2["延迟感知时空 Transformer"] --> N3
  N3["多步交通量预测"]
```

## 工程实践

对齐路段、传感器和数据可用时点；各预测步长、缺测条件与更新延迟需分开报告。

### 源码运行时序图

**不适用**：付费期刊/出版源未能获取全文，未见作者公开发布的官方训练或推理代码仓库。

## 评测与对比

可见表 2：PeMS08 的四档 MAE 为 12.56、13.54、14.23、15.12，STLPG 行为 13.43、14.32、15.12、16.21。表 3 的 PeMS04 去除 delay 模块后，15 分钟为 18.67 对完整模型 17.35；这是该表内的消融。

## 局限与风险

公开页面的部署主张不等于实测端到端延迟；未核实官方代码或独立现场验证。出版方目录与 PDF 封面 DOI 字符不同，本页按期刊目录做检索。

## 结论

目前仅收录已核实的来源和可见内容；在全文核验前保留草稿。

## 关联页面

- [《机器人传感器集成》](../methods/robot-sensor-integration.md)：对齐传感输入、时间戳与缺失值；不把下游预测当作传感器融合本身。
- [《机器人状态估计流程》](../methods/robot-state-estimation-workflow.md)：对照跨传感器数据质量与评估切分；状态估计和未来预测是不同目标。

## 参考来源

- [原文及核对记录](../../sources/papers/transformer-gnn-highway-traffic-forecasting.md)
- [主来源](https://www.inderscience.com/info/inarticle.php?artid=152190) · [出版方 PDF](https://www.inderscience.com/filter.php?aid=152190)

## 推荐继续阅读

先核查原文的数据切分和预测窗口，再对照[《机器人传感器集成》](../methods/robot-sensor-integration.md)设计目标领域的复验。
