---
type: entity
project_id: sensorium
tags:
  - paper
  - benchmark
  - evaluation
status: complete
updated: 2026-12-12
arxiv: "2610.41946"
code: https://github.com/nct-tso-robotics/tso_sensorium
related:
  - ../concepts/simulation-evaluation-infrastructure.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../overview/embodied-station-2026-11-03-49-papers-technology-map.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
original: ../../sources/papers/last500-20261212-590.md
sources:
  - ../../sources/papers/last500-20261212-590.md
  - ../../sources/papers/sensorium_arxiv_2610_41946.md
  - ../../sources/repos/sensorium.md
  - ../../sources/blogs/wechat_embodied_station_49_papers_sacq_action_aware_quantization_2026-11-03.md
summary: "Sensorium（arXiv:2610.41946）：Sensorium 基于 ROS 与 ROS 2 串联记录、处理、语义标注和回合数据导出，覆盖模型、离体与动物实验数据；主要贡献是可配置的数据工程流程。"
---

# Sensorium（arXiv:2610.41946）

**Sensorium**（*Sensorium: An Open-Source Multimodal Data Collection and Curation Library for Embodied Surgical AI*，[arXiv:2610.41946](https://arxiv.org/abs/2610.41946)，[代码](https://github.com/nct-tso-robotics/tso_sensorium)）来自 [具身智能小站 2026-11-03 盘点](../../sources/blogs/wechat_embodied_station_49_papers_sacq_action_aware_quantization_2026-11-03.md)，属「评测、数据与基准」组。

## 一句话定义

**Sensorium 基于 ROS 与 ROS 2 串联记录、处理、语义标注和回合数据导出，覆盖模型、离体与动物实验数据；主要贡献是可配置的数据工程流程。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sensorium | Sensorium: An Open-Source Multimodal Data Collection and Curation Library for Embodied Surgical AI | 本文方法 / 基准的简称 |

## 为什么重要

- 统一手术机器人多模态数据流程。
- 开源结论：**已开源**（步骤 2.5，2026-11-03）。仓库可达（git ls-remote）。
- 同期同组工作见 [动作感知量化、失败定位与可验证自主：具身智能小站 11-03 期 49 篇阅读坐标](../overview/embodied-station-2026-11-03-49-papers-technology-map.md)。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2610.41946](https://arxiv.org/abs/2610.41946) |
| **开源** | **已开源** |
| **要点** | Sensorium 基于 ROS 与 ROS 2 串联记录、处理、语义标注和回合数据导出，覆盖模型、离体与动物实验数据；主要贡献是可配置的数据工程流程。 |
| **文内指标** | 公众号未给具体数字，本页不引用。 |

## 源码运行时序图

以下为按仓库入口（`nct-tso-robotics/tso_sensorium`）推断的通用运行链路；入库日仅核实仓库可达，未逐文件阅读，具体脚本名以 README 为准。

```mermaid
sequenceDiagram
  participant U as 用户
  participant R as nct-tso-robotics/tso_sensorium
  participant E as 环境 / 数据
  participant M as 模型 / 策略
  U->>R: clone + 安装依赖（README）
  U->>E: 准备基准 / 数据集或真机接口
  U->>R: 训练或加载预训练权重
  R->>M: 构建 Sensorium 模型
  U->>R: 运行评测脚本
  R->>E: 重置环境、取观测
  E-->>M: 观测
  M-->>E: 动作 / 预测
  R-->>U: 指标与日志
```

## 实验与评测

- 公众号未给具体数字，本页不引用。
- **读法：** 入库线索来自策展；本轮已按固定版本原文复核关键实验与边界。本页只摘记关键口径，完整比较见原文各表。

## 与其他工作对比

- 横向索引见 [动作感知量化、失败定位与可验证自主：具身智能小站 11-03 期 49 篇阅读坐标](../overview/embodied-station-2026-11-03-49-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

**统一手术机器人多模态数据流程：Sensorium 基于 ROS 与 ROS 2 串联记录、处理、语义标注和回合数据导出，覆盖模型、离体与动物实验数据；主要贡献是可配置的数据工程流程。**

1. 开源边界：**已开源** — 仓库可达（git ls-remote）。
2. 核心机制：Sensorium 基于 ROS 与 ROS 2 串联记录、处理、语义标注和回合数据导出，覆盖模型、离体与动物实验数据；主要贡献是可配置的数据工程流程。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。

## 关联页面

- [simulation-evaluation-infrastructure](../concepts/simulation-evaluation-infrastructure.md)
- [vla](../methods/vla.md)
- [manipulation](../tasks/manipulation.md)
- [embodied-station-2026-11-03-49-papers-technology-map](../overview/embodied-station-2026-11-03-49-papers-technology-map.md)
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md) — 本页属于其 ③ 策略任务成功率评测层的数据供给侧而非基准本身：提供手术机器人多模态记录、标注与回合导出流程，防止把数据工程库误读成带统一指标、可直接比榜的评测基准。

## 参考来源

- [固定一手资料核对](../../sources/papers/last500-20261212-590.md)

- [sensorium_arxiv_2610_41946.md](../../sources/papers/sensorium_arxiv_2610_41946.md)
- [wechat_embodied_station_49_papers_sacq_action_aware_quantization_2026-11-03.md](../../sources/blogs/wechat_embodied_station_49_papers_sacq_action_aware_quantization_2026-11-03.md)
- [arXiv:2610.41946](https://arxiv.org/abs/2610.41946)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2610.41946)
- [https://github.com/nct-tso-robotics/tso_sensorium](https://github.com/nct-tso-robotics/tso_sensorium)


## 原文边界核对

表 1 统计不同数据收集场景的覆盖与录制后时间对齐，表 2 另汇总操作者的五点易用性评分。

对齐质量与可用性问卷都不构成医疗或临床有效性判断，本文仅收录记录及整理工具。

## 工程实践

对齐质量与可用性问卷都不构成医疗或临床有效性判断，本文仅收录记录及整理工具。


## 局限与风险

对齐质量与可用性问卷都不构成医疗或临床有效性判断，本文仅收录记录及整理工具。
