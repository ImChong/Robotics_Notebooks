---
type: entity
project_id: behavior-graphs
tags:
  - paper
  - benchmark
  - evaluation
status: complete
updated: 2026-12-12
arxiv: "2611.00405"
project: https://try.behavior-graphs.com/
related:
  - ../concepts/simulation-evaluation-infrastructure.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../overview/embodied-station-2026-11-03-49-papers-technology-map.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
original:
  - ../../sources/papers/last500-inbound-health-20261212-155.md
sources:
  - ../../sources/papers/last500-inbound-health-20261212-155.md
  - ../../sources/papers/behavior_graphs_arxiv_2611_00405.md
  - ../../sources/sites/behavior-graphs.md
  - ../../sources/blogs/wechat_embodied_station_49_papers_sacq_action_aware_quantization_2026-11-03.md
summary: "Behavior Graphs（arXiv:2611.00405）：Behavior Graphs 将无结构执行数据压缩成可解释行为图，帮助识别易失败阶段并指导补采示范。"
---

# Behavior Graphs（arXiv:2611.00405）

**Behavior Graphs**（*Behavior Graphs: Unsupervised Graph Structures for Interpreting Robot Deployment Data*，[arXiv:2611.00405](https://arxiv.org/abs/2611.00405)，[项目页](https://try.behavior-graphs.com/)）来自 [具身智能小站 2026-11-03 盘点](../../sources/blogs/wechat_embodied_station_49_papers_sacq_action_aware_quantization_2026-11-03.md)，属「评测、数据与基准」组。

## 一句话定义

**Behavior Graphs 将无结构执行数据压缩成可解释行为图，帮助识别易失败阶段并指导补采示范。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Behavior Graphs | Behavior Graphs: Unsupervised Graph Structures for Interpreting Robot Deployment Data | 本文方法 / 基准的简称 |

## 为什么重要

- 从部署轨迹中定位失败模式。其价值是把部署分析接回策略改进流程。
- 开源结论：**项目页未列 GitHub**（步骤 2.5，2026-11-03）。项目页 HTTP 200，未见 GitHub 链接或 coming soon 字样。
- 同期同组工作见 [动作感知量化、失败定位与可验证自主：具身智能小站 11-03 期 49 篇阅读坐标](../overview/embodied-station-2026-11-03-49-papers-technology-map.md)。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2611.00405](https://arxiv.org/abs/2611.00405) |
| **开源** | **项目页未列 GitHub** |
| **要点** | Behavior Graphs 将无结构执行数据压缩成可解释行为图，帮助识别易失败阶段并指导补采示范。 |
| **文内指标** | 公众号转述：其价值是把部署分析接回策略改进流程。 |

### 方法流程图

```mermaid
flowchart LR
    A["无结构部署执行轨迹"] --> B["无监督压缩为可解释行为图"]
    B --> C["定位易失败阶段与失败模式"]
    C --> D["指导补采针对性示范数据"]
    D --> E["反馈策略迭代改进"]
```

## 源码运行时序图

**不适用（项目页未列 GitHub）** — 项目页 HTTP 200，未见 GitHub 链接或 coming soon 字样。 不编造运行脚本；代码公开后再补。

## 实验与评测

- 公众号转述：其价值是把部署分析接回策略改进流程。
- **读法：** 本页为索引级摘要，依据公众号转述的官方摘要与仓库信息整理；逐项数字与 baseline 以原文 PDF 为准。

## 与其他工作对比

- 横向索引见 [动作感知量化、失败定位与可验证自主：具身智能小站 11-03 期 49 篇阅读坐标](../overview/embodied-station-2026-11-03-49-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

**从部署轨迹中定位失败模式：其价值是把部署分析接回策略改进流程。**

1. 开源边界：**项目页未列 GitHub** — 项目页 HTTP 200，未见 GitHub 链接或 coming soon 字样。
2. 核心机制：Behavior Graphs 将无结构执行数据压缩成可解释行为图，帮助识别易失败阶段并指导补采示范。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。

## 工程实践

可把节点用于检索待人工核对的原始片段，再验证它是否对应同一执行阶段。

## 局限与风险

无监督相关结构不能替代动作意图因果标注，也不能证明部署成功率提升。

### 原文核对：证据与适用边界

Table II 是覆盖 43 个数据集的进度估计；Table III 单列子任务切分消融。

无监督相关结构不能替代动作意图因果标注，也不能证明部署成功率提升。

## 关联页面

- [simulation-evaluation-infrastructure](../concepts/simulation-evaluation-infrastructure.md)
- [vla](../methods/vla.md)
- [manipulation](../tasks/manipulation.md)
- [embodied-station-2026-11-03-49-papers-technology-map](../overview/embodied-station-2026-11-03-49-papers-technology-map.md)
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md) — 本页可归入其 ③ 策略任务成功率评测层的部署后归因环节：把部署轨迹压成行为图定位易失败阶段，防止只看聚合成功率均值而掩盖长尾失败阶段。

## 参考来源

- [固定版原文核对](../../sources/papers/last500-inbound-health-20261212-155.md)

- [behavior_graphs_arxiv_2611_00405.md](../../sources/papers/behavior_graphs_arxiv_2611_00405.md)
- [wechat_embodied_station_49_papers_sacq_action_aware_quantization_2026-11-03.md](../../sources/blogs/wechat_embodied_station_49_papers_sacq_action_aware_quantization_2026-11-03.md)
- [arXiv:2611.00405](https://arxiv.org/abs/2611.00405)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2611.00405)
- [项目页](https://try.behavior-graphs.com/)
