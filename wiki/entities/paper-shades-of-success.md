---
type: entity
project_id: shades-of-success
tags:
  - paper
  - benchmark
  - evaluation
status: complete
updated: 2026-12-12
arxiv: "2611.01250"
project: https://spectra-manip.github.io/
related:
  - ../concepts/simulation-evaluation-infrastructure.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../overview/embodied-station-2026-11-03-49-papers-technology-map.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
original: ../../sources/papers/last500-20261212-593.md
sources:
  - ../../sources/papers/last500-20261212-593.md
  - ../../sources/papers/shades_of_success_arxiv_2611_01250.md
  - ../../sources/sites/shades-of-success.md
  - ../../sources/blogs/wechat_embodied_station_49_papers_sacq_action_aware_quantization_2026-11-03.md
summary: "Shades of Success（arXiv:2611.01250）：从成功示范中学习物体相对位姿约束，按任务进度衡量执行偏差。"
---

# Shades of Success（arXiv:2611.01250）

**Shades of Success**（*Shades of Success: Evaluating Manipulation Quality from Object-Centric Constraints*，[arXiv:2611.01250](https://arxiv.org/abs/2611.01250)，[项目页](https://spectra-manip.github.io/)）来自 [具身智能小站 2026-11-03 盘点](../../sources/blogs/wechat_embodied_station_49_papers_sacq_action_aware_quantization_2026-11-03.md)，属「评测、数据与基准」组。

## 一句话定义

**从成功示范中学习物体相对位姿约束，按任务进度衡量执行偏差。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Shades of Success | Shades of Success: Evaluating Manipulation Quality from Object-Centric Constraints | 本文方法 / 基准的简称 |

## 为什么重要

- 成功之外，评估操作质量。适合补充二元成功率，重点区分刚体操作的几何质量与任务是否完成。
- 开源结论：**项目页未列 GitHub**（步骤 2.5，2026-11-03）。项目页 HTTP 200，未见 GitHub 链接或 coming soon 字样。
- 同期同组工作见 [动作感知量化、失败定位与可验证自主：具身智能小站 11-03 期 49 篇阅读坐标](../overview/embodied-station-2026-11-03-49-papers-technology-map.md)。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2611.01250](https://arxiv.org/abs/2611.01250) |
| **开源** | **项目页未列 GitHub** |
| **要点** | 从成功示范中学习物体相对位姿约束，按任务进度衡量执行偏差。 |
| **文内指标** | 公众号转述：适合补充二元成功率，重点区分刚体操作的几何质量与任务是否完成。 |

### 方法流程图

```mermaid
flowchart LR
    A["成功操作示范轨迹"] --> B["学习物体相对位姿约束"]
    C["待测执行轨迹"] --> D["按任务进度计算几何执行偏差"]
    B --> D
    D --> E["细粒度操作质量评估 (补充二元成功率)"]
```

## 源码运行时序图

**不适用（项目页未列 GitHub）** — 项目页 HTTP 200，未见 GitHub 链接或 coming soon 字样。 不编造运行脚本；代码公开后再补。

## 实验与评测

- 公众号转述：适合补充二元成功率，重点区分刚体操作的几何质量与任务是否完成。
- **读法：** 入库线索来自策展；本轮已按固定版本原文复核关键实验与边界。本页只摘记关键口径，完整比较见原文各表。

## 与其他工作对比

- 横向索引见 [动作感知量化、失败定位与可验证自主：具身智能小站 11-03 期 49 篇阅读坐标](../overview/embodied-station-2026-11-03-49-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

**成功之外，评估操作质量：适合补充二元成功率，重点区分刚体操作的几何质量与任务是否完成。**

1. 开源边界：**项目页未列 GitHub** — 项目页 HTTP 200，未见 GitHub 链接或 coming soon 字样。
2. 核心机制：从成功示范中学习物体相对位姿约束，按任务进度衡量执行偏差。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。

## 关联页面

- [simulation-evaluation-infrastructure](../concepts/simulation-evaluation-infrastructure.md)
- [vla](../methods/vla.md)
- [manipulation](../tasks/manipulation.md)
- [embodied-station-2026-11-03-49-papers-technology-map](../overview/embodied-station-2026-11-03-49-papers-technology-map.md)
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md) — 本页可归入其 ③ 策略任务成功率评测层的过程/质量评测：按任务进度衡量物体相对位姿约束偏差，防止二元成功率掩盖刚体操作的几何质量差异。

## 参考来源

- [固定一手资料核对](../../sources/papers/last500-20261212-593.md)

- [shades_of_success_arxiv_2611_01250.md](../../sources/papers/shades_of_success_arxiv_2611_01250.md)
- [wechat_embodied_station_49_papers_sacq_action_aware_quantization_2026-11-03.md](../../sources/blogs/wechat_embodied_station_49_papers_sacq_action_aware_quantization_2026-11-03.md)
- [arXiv:2611.01250](https://arxiv.org/abs/2611.01250)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2611.01250)
- [项目页](https://spectra-manip.github.io/)


## 原文边界核对

文章将物体中心约束评估与任务完成标签分离，报告与人工评判的一个 Spearman ρ=0.81。

排序一致性不是成功率或物理安全检测，也不能仅凭这个指标推给所有动作质量标准。

## 工程实践

排序一致性不是成功率或物理安全检测，也不能仅凭这个指标推给所有动作质量标准。


## 局限与风险

排序一致性不是成功率或物理安全检测，也不能仅凭这个指标推给所有动作质量标准。
