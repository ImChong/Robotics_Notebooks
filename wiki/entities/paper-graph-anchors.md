---
type: entity
project_id: graph-anchors
tags: [paper, world-model, planning]
status: complete
updated: 2026-12-10
arxiv: "2611.34509"
venue: "arXiv 预印本"
project: "https://syed-nazmus-sakib.github.io/graph-anchors/"
code: "https://github.com/syed-nazmus-sakib/graph-anchors"
summary: "在冻结世界模型的训练轨迹上建经验图，按图检索近处子目标，避免直接追远处目标的潜空间距离。"
original: ../../sources/papers/graph-anchors-arxiv-2611-34509.md
sources:
  - ../../sources/papers/graph-anchors-arxiv-2611-34509.md
related:
  - ../methods/generative-world-models.md
  - ../methods/agent-planning-feedback.md
  - ./paper-lewm.md
---

# Graph Anchors：用图锚点做潜在世界模型的长程规划 / Long-Horizon Planning with Latent World Models via Graph Anchors

## 一句话定义

在冻结世界模型的训练轨迹上建经验图，按图检索近处子目标，避免直接追远处目标的潜空间距离。

## 英文缩写速查

| 缩写 | 全称 | 说明 |
|---|---|---|
| MPC | Model Predictive Control | 给定短期目标滚动规划 |
| CEM | Cross-Entropy Method | 采样并迭代优化动作序列 |
| LeWM | LeWorldModel | 论文用于验证的冻结潜在世界模型 |

## 为什么重要

当图像目标隔得很远，潜空间距离可能不给出正确前进方向；接触时又可能对手臂移动比对物体移动更敏感。加大搜索预算并不修复错误的目标信号。

## 核心原理与方法

离线编码训练轨迹，连有向时间边和受阈值限制的相似节点边；评测轨迹不参加建图。线上将当前观测和目标映射到图节点，缓存反向 Dijkstra 路径，取前方数步的记录帧作锚点。局部 CEM 按预测轨迹最接近锚点的代价选动作；接触模式缩小步跨度、增大跨轨迹切换代价。

```mermaid
flowchart LR
  A["训练视频帧与冻结编码器"] --> B["构建有向时间边与近邻边"]
  B --> C["当前观测到目标的经验图路径"]
  C --> D["选择近期锚点"]
  D --> E["冻结世界模型上的局部 MPC"]
  E --> F["执行并重新观测"]
  F --> C
```

## 工程实践

代码 MIT，发布了建图、策略封装、评测脚本及上游依赖入口；部分实验还依赖 LeWM 检查点和第三方数据。运行时序静态核对 graph_anchors/graph_policy.py 的 get_action 与内层规划器接口，未跑完整实验。

```mermaid
sequenceDiagram
  participant W as 仿真评测环境
  participant P as GraphWaypointPolicy
  participant G as 经验图
  participant M as 内层 MPC
  W->>P: 传入当前帧和目标
  P->>G: 在重规划周期选择锚点
  G-->>P: 返回目标帧索引或无锚点
  P->>M: 有锚点则替换局部目标
  M-->>W: 返回动作
```

### 源码运行时序图

**不适用**：官方入口 https://github.com/syed-nazmus-sakib/graph-anchors 经核查仅包含项目静态主页或占位说明，未提供可独立运行的训练/推理代码入口。

## 实验与评测

表 1 同组起终点中，导航配置让 PointMaze-Medium（d=200）从 13% 到 85%，Large（d=400）从 8% 到 87%；Push-T（d=150）需接触配置才从 5% 到 71%，导航配置只有 30%。接触配置在 Large（另训检查点）反而只有 13%。作者附录报告 Large 的导航结果在重训检查点为 76%。

## 对比

经验图依赖记录轨迹覆盖，不能弥补局部模型错过首次接触。这篇论文是仿真世界模型规划，不是指定对象的跟人或行人避让方案，未做这类真机验证。从 [LeWM](./paper-lewm.md) 的冻结基线读起，区分策略接口变化与模型训练变化。

## 结论

先验证目标距离是否与真实进度一致；如果远目标成本失真，再评估用可达的短段参考替代它。

## 局限与风险

任务级配置不可混报；图连通或图中有近邻，不等于机体能执行示范中的动作。

## 关联页面

- [生成式世界模型](../methods/generative-world-models.md)
- [规划与反馈](../methods/agent-planning-feedback.md)
- [LeWM](./paper-lewm.md)

## 参考来源

- [原文及源码归档](../../sources/papers/graph-anchors-arxiv-2611-34509.md)

## 推荐继续阅读

- [作者项目页](https://syed-nazmus-sakib.github.io/graph-anchors/)
