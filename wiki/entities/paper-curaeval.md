---
type: entity
project_id: curaeval
tags:
  - paper
  - data-collection
  - evaluation
status: complete
updated: 2027-01-02
arxiv: "2610.38221"
code: https://github.com/jiuyixu25/CuraEval
related:
  - ../queries/embodied-eval-benchmark-selection-loop.md
  - ../concepts/embodied-data-collection-four-layers-taxonomy.md
  - ../methods/imitation-learning.md
  - ../concepts/simulation-evaluation-infrastructure.md
  - ../overview/embodied-station-2026-10-30-28-papers-technology-map.md
original:
  - ../../sources/papers/next500-inbound-health-20261212-198.md
sources:
  - ../../sources/papers/next500-inbound-health-20261212-198.md
  - ../../sources/blogs/wechat_senlanke_weekly_manipulation_2026-10-26_30.md
  - ../../sources/papers/curaeval_arxiv_2610_38221.md
  - ../../sources/repos/curaeval.md
  - ../../sources/blogs/wechat_embodied_station_28_papers_event2reward_progress_rewards_2026-10-30.md
summary: "CuraEval（arXiv:2610.38221）：CuraEval 在混合技能数据上控制子集大小与训练预算，比较筛选、随机抽样和全量训练。"
authors:
  - "Jiuyi Xu"
  - "Meida Chen"
  - "Yang Ye"
  - "Yangming Shi"
institutions: [northeastern-us]
---

# CuraEval（arXiv:2610.38221）

**CuraEval**（*CuraEval: Evaluating Demonstration Curation on Mixed-Skill Robot Data*，[arXiv:2610.38221](https://arxiv.org/abs/2610.38221)，[代码](https://github.com/jiuyixu25/CuraEval)）来自 [具身智能小站 2026-10-30 盘点](../../sources/blogs/wechat_embodied_station_28_papers_event2reward_progress_rewards_2026-10-30.md)，属「示范数据与评测」组。

> 署名核对（2027-01-02）：[arXiv:2610.38221v1 作者元数据](https://arxiv.org/abs/2610.38221v1)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2610.38221v1) 中明确匹配的已注册机构：Northeastern University。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

**CuraEval 在混合技能数据上控制子集大小与训练预算，比较筛选、随机抽样和全量训练。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| CuraEval | CuraEval: Evaluating Demonstration Curation on Mixed-Skill Robot Data | 本文方法 / 基准的简称 |

## 为什么重要

- 筛掉示范之前，先检验随机基线。调整评测协议会改变收益方向，提醒数据清洗结论必须附带统计口径。
- 开源结论：**已开源**（步骤 2.5，2026-10-30）。仓库可达（git ls-remote）。
- 同期同组工作见 [进度奖励、接触监督与规划验证：具身智能小站 10-30 期 28 篇阅读坐标](../overview/embodied-station-2026-10-30-28-papers-technology-map.md)。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2610.38221](https://arxiv.org/abs/2610.38221) |
| **开源** | **已开源** |
| **要点** | CuraEval 在混合技能数据上控制子集大小与训练预算，比较筛选、随机抽样和全量训练。 |
| **文内指标** | 公众号转述：调整评测协议会改变收益方向，提醒数据清洗结论必须附带统计口径。 |

## 源码运行时序图

以下为按仓库入口（`jiuyixu25/CuraEval`）推断的通用运行链路；入库日仅核实仓库可达，未逐文件阅读，具体脚本名以 README 为准。

```mermaid
sequenceDiagram
  participant U as 用户
  participant R as jiuyixu25/CuraEval
  participant E as 环境 / 数据
  participant M as 模型 / 策略
  U->>R: clone + 安装依赖（README）
  U->>E: 准备基准 / 数据集或真机接口
  U->>R: 训练或加载预训练权重
  R->>M: 构建 CuraEval 模型
  U->>R: 运行评测脚本
  R->>E: 重置环境、取观测
  E-->>M: 观测
  M-->>E: 动作 / 预测
  R-->>U: 指标与日志
```

## 实验与评测

- 公众号转述：调整评测协议会改变收益方向，提醒数据清洗结论必须附带统计口径。
- **读法：** 本页为索引级摘要，依据公众号转述的官方摘要与仓库信息整理；逐项数字与 baseline 以原文 PDF 为准。

## 与其他工作对比

- 横向索引见 [进度奖励、接触监督与规划验证：具身智能小站 10-30 期 28 篇阅读坐标](../overview/embodied-station-2026-10-30-28-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

**筛掉示范之前，先检验随机基线：调整评测协议会改变收益方向，提醒数据清洗结论必须附带统计口径。**

1. 开源边界：**已开源** — 仓库可达（git ls-remote）。
2. 核心机制：CuraEval 在混合技能数据上控制子集大小与训练预算，比较筛选、随机抽样和全量训练。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。

## 工程实践

先固定训练及数据量，再报告与随机子集、全量示范的两种对照。

## 局限与风险

与示范长度相关的选择分不是跨任务因果指标。

### 原文核对：证据与适用边界

表 1 方块任务每训练种子 200 个最终 rollout；显著性比较相对等规模随机子集并作 Holm 校正。

与示范长度相关的选择分不是跨任务因果指标。

## 关联页面

- [Behavior Cloning（行为克隆）](../methods/behavior-cloning.md) — 示范筛选与随机抽样应在相同监督接口、子集规模和训练预算下比较，避免将数据量收益误算成筛选收益。

- [embodied-data-collection-four-layers-taxonomy](../concepts/embodied-data-collection-four-layers-taxonomy.md)
- [imitation-learning](../methods/imitation-learning.md)
- [simulation-evaluation-infrastructure](../concepts/simulation-evaluation-infrastructure.md)
- [embodied-station-2026-10-30-28-papers-technology-map](../overview/embodied-station-2026-10-30-28-papers-technology-map.md)
- [Query：具身大模型评测基准选型](../queries/embodied-eval-benchmark-selection-loop.md)

## 参考来源

- [固定版原文核对](../../sources/papers/next500-inbound-health-20261212-198.md)

- [curaeval_arxiv_2610_38221.md](../../sources/papers/curaeval_arxiv_2610_38221.md)
- [wechat_embodied_station_28_papers_event2reward_progress_rewards_2026-10-30.md](../../sources/blogs/wechat_embodied_station_28_papers_event2reward_progress_rewards_2026-10-30.md)
- [arXiv:2610.38221](https://arxiv.org/abs/2610.38221)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2610.38221)
- [https://github.com/jiuyixu25/CuraEval](https://github.com/jiuyixu25/CuraEval)
