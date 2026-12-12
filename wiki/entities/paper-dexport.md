---
type: entity
project_id: dexport
tags:
  - paper
  - data-collection
  - demonstration
status: complete
updated: 2026-12-12
arxiv: "2610.32969"
project: https://amberxie88.github.io/dexport/
related:
  - ../concepts/embodied-data-collection-four-layers-taxonomy.md
  - ../methods/imitation-learning.md
  - ../tasks/teleoperation.md
  - ../concepts/dexterous-kinematics.md
  - ../overview/embodied-station-2026-10-29-58-papers-technology-map.md
original:
  - ../../sources/papers/last500-inbound-health-20261212-225.md
sources:
  - ../../sources/papers/last500-inbound-health-20261212-225.md
  - ../../sources/papers/dexport_arxiv_2610_32969.md
  - ../../sources/sites/dexport.md
  - ../../sources/blogs/wechat_embodied_station_58_papers_diverse_demonstrations_2026-10-29.md
summary: "DexPort（arXiv:2610.32969）：DexPort复用采集与部署的手部硬件，用少量参数化技能协调手指；四项真机任务显示，接触时应记录指令而非仅记录关节状态。"
---

# DexPort（arXiv:2610.32969）

**DexPort**（*DexPort: A Hand-Held Skill Interface for Dexterous Hand Data Collection*，[arXiv:2610.32969](https://arxiv.org/abs/2610.32969)，[项目页](https://amberxie88.github.io/dexport/)）来自 [具身智能小站 2026-10-29 盘点](../../sources/blogs/wechat_embodied_station_58_papers_diverse_demonstrations_2026-10-29.md)，属「示范数据与数据引擎」组。

## 一句话定义

**DexPort复用采集与部署的手部硬件，用少量参数化技能协调手指；四项真机任务显示，接触时应记录指令而非仅记录关节状态。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| DexPort | DexPort: A Hand-Held Skill Interface for Dexterous Hand Data Collection | 本文方法 / 基准的简称 |

## 为什么重要

- 手持灵巧手采集，保留真正的动作指令。
- 开源结论：**已开源**（步骤 2.5，2026-10-29）。公众号未给代码链接；项目页链接的 amazon-far/dexport 经 git ls-remote 可达。
- 同期同组工作见 [多样成功示范、触觉工具链与预见式感知：具身智能小站 10-29 期 58 篇阅读坐标](../overview/embodied-station-2026-10-29-58-papers-technology-map.md)。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2610.32969](https://arxiv.org/abs/2610.32969) |
| **开源** | **已开源** |
| **要点** | DexPort复用采集与部署的手部硬件，用少量参数化技能协调手指；四项真机任务显示，接触时应记录指令而非仅记录关节状态。 |
| **文内指标** | 公众号未给具体数字，本页不引用。 |

## 核心流程图

依据原论文方法部分整理，具体假设和评测条件请参阅原文。

```mermaid
flowchart TD
  A["操作者移动手持设备"] --> B["记录腕部运动"]
  C["操作者选择或调整技能"] --> D["协调手指运动"]
  D --> E["记录关节目标指令与实测状态"]
  B --> F["采集图像与示范"]
  E --> F
  F --> G["行为克隆训练视觉运动策略"]
  G --> H["机器人执行腕部运动与手部指令"]
  I["相同手部与相机模块"] --> F
  I --> H
```

## 源码运行时序图

**不适用（已开源）** — 公众号未给代码链接；项目页链接的 amazon-far/dexport 经 git ls-remote 可达。 不编造运行脚本；代码公开后再补。

## 实验与评测

- 公众号未给具体数字，本页不引用。
- **读法：** 本页为索引级摘要，依据公众号转述的官方摘要与仓库信息整理；逐项数字与 baseline 以原文 PDF 为准。

## 与其他工作对比

- 横向索引见 [多样成功示范、触觉工具链与预见式感知：具身智能小站 10-29 期 58 篇阅读坐标](../overview/embodied-station-2026-10-29-58-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

**手持灵巧手采集，保留真正的动作指令：DexPort复用采集与部署的手部硬件，用少量参数化技能协调手指；四项真机任务显示，接触时应记录指令而非仅记录关节状态。**

1. 开源边界：**已开源** — 公众号未给代码链接；项目页链接的 amazon-far/dexport 经 git ls-remote 可达。
2. 核心机制：DexPort复用采集与部署的手部硬件，用少量参数化技能协调手指；四项真机任务显示，接触时应记录指令而非仅记录关节状态。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。

## 工程实践

对数据接口验收时分开记录采集时长、可用轨迹数与迁移后机器人表现。

## 局限与风险

采集更快不等于所有轨迹成功，也不意味着直接适配其他构型、任务或操作者。

### 原文核对：证据与适用边界

Table II 统计固定 30 分钟采集窗口的轨迹数量，Table I 则比较不同演示接口的能力。

采集更快不等于所有轨迹成功，也不意味着直接适配其他构型、任务或操作者。

## 关联页面

- [embodied-data-collection-four-layers-taxonomy](../concepts/embodied-data-collection-four-layers-taxonomy.md)
- [imitation-learning](../methods/imitation-learning.md)
- [teleoperation](../tasks/teleoperation.md)
- [dexterous-kinematics](../concepts/dexterous-kinematics.md)
- [embodied-station-2026-10-29-58-papers-technology-map](../overview/embodied-station-2026-10-29-58-papers-technology-map.md)

## 参考来源

- [固定版原文核对](../../sources/papers/last500-inbound-health-20261212-225.md)

- [dexport_arxiv_2610_32969.md](../../sources/papers/dexport_arxiv_2610_32969.md)
- [wechat_embodied_station_58_papers_diverse_demonstrations_2026-10-29.md](../../sources/blogs/wechat_embodied_station_58_papers_diverse_demonstrations_2026-10-29.md)
- [arXiv:2610.32969](https://arxiv.org/abs/2610.32969)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2610.32969)
- [项目页](https://amberxie88.github.io/dexport/)
