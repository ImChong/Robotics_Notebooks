---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2106.11810"
venue: "2021"
summary: "RCL Awesome WAM 清单收录（Benchmarks & simulators）；细节以原文 PDF / 项目页为准。"
original: ../../sources/papers/rcl_awesome_wam_2106_11810_nuplan-a-closed-loop-ml-based-planning-b.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2106_11810_nuplan-a-closed-loop-ml-based-planning-b.md
  - ../../sources/papers/rcl_awesome_wam_catalog.md
  - ../../sources/repos/awesome-world-action-models-rcl.md
related:
  - paper-rcl-wam-robot-learning-control-survey.md
  - ../overview/rcl-awesome-wam-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
authors:
  - "Holger Caesar"
  - "Juraj Kabzan"
  - "Kok Seang Tan"
  - "Whye Kit Fong"
  - "Eric Wolff"
  - "Alex Lang"
  - "Luke Fletcher"
  - "Oscar Beijbom"
  - "Sammy Omari"
---

# NuPlan

**NuPlan: A closed-loop ML-based planning benchmark for autonomous vehicles** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 040/564** 篇，分组 **Benchmarks & simulators**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2106.11810v4 作者元数据](https://arxiv.org/abs/2106.11810v4)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

RCL Awesome WAM 清单收录（Benchmarks & simulators）；细节以原文 PDF / 项目页为准。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- RCL Awesome WAM 清单收录（Benchmarks & simulators）；细节以原文 PDF / 项目页为准。
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
  USER["用户提交 ML 规划代码<br/>按模板、容器化打包"] --> SRV["评测服务器<br/>在保密测试集上闭环评测"]
  DATA["nuPlan 数据<br/>自动标注轨迹 / 语义地图<br/>（端到端开环方法可直接用原始传感器）"] --> PLAN
  SRV --> PLAN["Planner：被查询某时间步<br/>返回 ego 的规划位置与朝向"]
  PLAN --> CTRL["提供的控制器<br/>紧跟规划轨迹"]
  CTRL --> MOTION["预定义运动模型<br/>仿真 ego 运动"]
  MOTION -->|"闭环：新状态进入下一时间步"| PLAN
  AGENTS["其他智能体<br/>非反应式：回放观测轨迹<br/>反应式：提供规划模型"] --> PLAN
  MOTION --> TRAJ["最终实际行驶轨迹"]
  TRAJ --> METRIC["规划指标<br/>通用：交通规则违反 / 与人类驾驶相似度 / 车辆动力学 / 目标达成<br/>另有场景化指标"]
```

图依据：论文 §4.1 Overview、§4.2 Tasks（开环 / 非反应式闭环 / 反应式闭环）、§4.3 Metrics；本篇为基准论文，图仅表示论文自述的评测协议，开环任务中规划轨迹不控制车辆（图中仅画闭环路径）。

## 核心机制（归纳）

### 策展导读要点

RCL Awesome WAM 清单收录（Benchmarks & simulators）；细节以原文 PDF / 项目页为准。

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 040/564 |
| 分组 | Benchmarks & simulators |
| 出处 | 2021 |
| 论文 | <https://arxiv.org/abs/2106.11810> |
| 项目页 | <https://motional.com/news/nuplan-closed-loop-ml-based-planning-benchmark-autonomous-vehicles> |
| 子类 / 象限 | 自动驾驶基准 · 驾驶仿真 · 驾驶数据 · 评测协议与诊断 · 不适用 |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2106.11810) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **Benchmarks & simulators** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「NuPlan」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Benchmarks & simulators**，以及 Contribution 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 常见误区与局限

1. 不要把 Awesome 条目的 Contribution 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World-Action Models（RCL）](paper-rcl-wam-robot-learning-control-survey.md)
- 技术地图：[RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/rcl_awesome_wam_2106_11810_nuplan-a-closed-loop-ml-based-planning-b.md`](../../sources/papers/rcl_awesome_wam_2106_11810_nuplan-a-closed-loop-ml-based-planning-b.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2106.11810>
- [arXiv PDF](https://arxiv.org/pdf/2106.11810)：已通读方法部分（实验与附录以略读为准）：摘要、§1 引言、§2 相关工作、§3 数据集、§4 基准（概览/任务/指标）、§5 结论

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2106.11810)
