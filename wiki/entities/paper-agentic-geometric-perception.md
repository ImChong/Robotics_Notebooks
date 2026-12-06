---
type: entity
project_id: agentic-geometric-perception
arxiv: "2612.06322"
venue: "arXiv preprint"
project: https://agentic-geometric-perception.github.io/
tags: [paper, nvidia, umich, purdue, kaist, 3d-reconstruction, geometric-perception]
status: complete
date: 2026-12-03
updated: 2026-12-06
summary: "让现成编码智能体在测试时按样本构造程序，选择、组合并核验深度、匹配、位姿和轨迹等几何工具，再输出数值结果。"
original:
  - ../../sources/papers/agentic_geometric_perception_arxiv_2612_06322.md
sources:
  - ../../sources/papers/agentic_geometric_perception_arxiv_2612_06322.md
  - ../../sources/sites/agentic-geometric-perception.md
  - ../../sources/repos/nvlabs-spatialclaw-agentic-geometric-perception.md
related:
  - ../methods/visual-3d-reconstruction.md
  - ../methods/agent-tool-use-interface.md
  - ../queries/robot-perception-stack-selection-loop.md
---

# 智能体式几何感知：为每个输入搜索推断程序 / Agentic Geometric Perception

## 一句话定义

让现成编码智能体在测试时按样本构造程序，选择、组合并核验深度、匹配、位姿和轨迹等几何工具，再输出数值结果。

## 英文缩写速查

| 缩写 | 英文全称 | 本文意义 |
| --- | --- | --- |
| AGP | Agentic Geometric Perception | 按样本搜索几何感知推断流程 |
| SLAM | Simultaneous Localization and Mapping | 位姿估计与建图工具的一类 |
| PSNR | Peak Signal-to-Noise Ratio | 新视角合成的像素度量之一 |

## 核心信息

| 项目 | 内容 |
| --- | --- |
| 作者 | Seokju Cho、Chan Hee Song、Abhishek Badki、Hang Su、Bowen Wen、Ryo Hachiuma、Byung-Kwan Lee、Siyi Chen、Valts Blukis、Chiao-An Yang、Sifei Liu、Stan Birchfield、Jan Kautz、Seungryong Kim、Yu-Chiang Frank Wang、Min-Hung Chen |
| 机构 | NVIDIA、密歇根大学安娜堡分校、普渡大学、KAIST |
| 论文 | [arXiv:2612.06322v1](https://arxiv.org/abs/2612.06322v1) · [HTML](https://arxiv.org/html/2612.06322v1) · [PDF](https://arxiv.org/pdf/2612.06322v1)，2026-12-03 |
| 开放状态 | 作者项目页连到 NVlabs/SpatialClaw 中本论文的独立子目录；固定提交 15e8772 的子目录只有 README（复现提示和任务契约），没有本论文可直接运行的容器、调度或评分实现。与 SpatialClaw 原论文不重复。 |

## 为什么重要

低重叠、遮挡或剧烈视角变化时，同一个固定目标和线索可能都会失效。该工作搜索的是使用何种线索和程序，不是给既定目标做更多迭代，也不是简单选一个专家。

## 核心原理

1. 给单个样本和任务说明，包括输入、目标、格式、工具、时间预算；不提供该样本真值。
2. 编码智能体在隔离环境调用现成感知模型或经典几何，把中间结果作为下一轮证据，可切换匹配、轨迹或渲染等策略。
3. 工具返回格式和诊断；评测器脱离推断，以官方指标评分。较大的基准按固定种子抽样，所有比较用同样的输入。

### 流程总览

```mermaid
flowchart TD
  A["样本与任务契约"] --> B["现成编码智能体"]
  B --> C["写程序并运行感知或几何工具"]
  C --> D{"信号足够且结果有效？"}
  D -->|否| B
  D -->|是| E["提交数值几何结果"]
  E --> F["独立评测器用真值评分"]
```

## 实验与对比

| 证据 | 作者报告 | 使用条件 |
| --- | --- | --- |
| 表 1：12 项任务、16 个设置 | GPT-6 Astra 实例在 15 个设置超过所比最强单一方法 | 不是平均提升 5.8×，最大倍率绑定特定任务和度量 |
| 表 3：逐样本 oracle | 在其中 15 个有可比结果设置里优于使用真值选最强三方法之一的 oracle 中的 12 个 | 表明某些增益来自工具组合和几何约束，并不覆盖所有样本 |
| 表 4：HAMMER 深度 | 最强传统对照 71.4；带学习工具实例 68.6，去除学习工具 75.1 | 工具并非越多越好，要报告退步项 |

## 结论

优先作为离线几何审计、伪标签或感知管线发现手段；对在线机器人可先蒸馏稳定程序，而非直接塞进控制环。

## 源码运行时序图

**不适用。** [固定提交](https://github.com/NVlabs/SpatialClaw/tree/15e87728e65f10dbdd6f0d3ee141d03f3e1fa319/agentic_geometric_perception)只提供复现说明；不是可运行代码，所以上图不是源码调用时序。

## 工程实践

保留统一数据划分、置信度、实际 token/耗时与工具失败率。论文附录 A 给出的单样本上限为 60/90/180 分钟；该上限不是平均延迟，运行资源与访问模型另行核验。

## 局限与风险

成绩依赖基座模型、工具库和可承担的运行预算；不证明实时部署、真机控制可靠性或传感器失效下可用。

## 关联页面

- [视觉三维重建](../methods/visual-3d-reconstruction.md)
- [智能体工具接口](../methods/agent-tool-use-interface.md)
- [机器人视觉感知栈选型闭环知识链](../queries/robot-perception-stack-selection-loop.md)：对照深度、匹配、位姿等几何感知工具在感知栈中的组合与离线/在线预算边界。

## 参考来源

- [论文 v1 核读归档](../../sources/papers/agentic_geometric_perception_arxiv_2612_06322.md)
- [官方项目与发布状态归档](../../sources/sites/agentic-geometric-perception.md)

- [官方仓库复现说明核查](../../sources/repos/nvlabs-spatialclaw-agentic-geometric-perception.md)

## 推荐继续阅读

- [阅读原文及评测附录](https://arxiv.org/html/2612.06322v1)
- [查看官方项目](https://agentic-geometric-perception.github.io/)
