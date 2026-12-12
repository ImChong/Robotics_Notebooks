---
type: entity
project_id: pixel
tags:
  - paper
  - data-collection
  - cross-embodiment
status: complete
updated: 2026-11-04
arxiv: "2611.03648"
project: https://pixel-robot.com/pixel/
related:
  - ../concepts/embodied-data-collection-four-layers-taxonomy.md
  - ../tasks/teleoperation.md
  - ../methods/imitation-learning.md
  - ../overview/embodied-station-2026-11-04-57-papers-technology-map.md
sources:
  - ../../sources/papers/pixel_arxiv_2611_03648.md
  - ../../sources/sites/pixel.md
  - ../../sources/blogs/wechat_embodied_station_57_papers_da_reward_model_failure_2026-11-04.md
summary: "Pixel（arXiv:2611.03648）：围绕全栈协同设计连接轮式人形硬件、手持采集、全身控制和策略训练；展示主动感知与移动双臂协作，适合系统团队检查各层之间的能力错配。"
original:
  - ../../sources/papers/next500-20261212-rank-316.md
---

# Pixel（arXiv:2611.03648）

**Pixel**（*Pixel: A Co-Designed Full-Stack Robot System for Learning General-Purpose Mobile Manipulation*，[arXiv:2611.03648](https://arxiv.org/abs/2611.03648)，[项目页](https://pixel-robot.com/pixel/)）来自 [具身智能小站 2026-11-04 盘点](../../sources/blogs/wechat_embodied_station_57_papers_da_reward_model_failure_2026-11-04.md)，属「数据采集与跨形态迁移」组。

## 一句话定义

**围绕全栈协同设计连接轮式人形硬件、手持采集、全身控制和策略训练；展示主动感知与移动双臂协作，适合系统团队检查各层之间的能力错配。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Pixel | Pixel: A Co-Designed Full-Stack Robot System for Learning General-Purpose Mobile Manipulation | 本文方法 / 基准的简称 |

## 工程实践

真实结果以指定机体、感知和工具为条件；不能据全栈设计优劣保证部署安全。

## 局限与风险

真实结果以指定机体、感知和工具为条件；不能据全栈设计优劣保证部署安全。

## 为什么重要

- 把硬件、数据与学习流程一起设计。
- 开源结论：**待发布**（步骤 2.5，2026-11-04）。项目页 HTTP 200，标注 Open Sourced Soon!（curl 扫描）。
- 同期同组工作见 [VLM 奖励评估、动作动力学与开放权重机器人智能体：具身智能小站 11-04 期 57 篇阅读坐标](../overview/embodied-station-2026-11-04-57-papers-technology-map.md)。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2611.03648](https://arxiv.org/abs/2611.03648) |
| **开源** | **待发布** |
| **要点** | 围绕全栈协同设计连接轮式人形硬件、手持采集、全身控制和策略训练；展示主动感知与移动双臂协作，适合系统团队检查各层之间的能力错配。 |
| **文内指标** | 公众号未给具体数字，本页不引用。 |

### 方法流程图

```mermaid
flowchart LR
    A["轮式人形硬件协同设计"] --> B["手持示范数据采集"]
    B --> C["策略训练"]
    C --> D["全身控制执行"]
    D -->|"主动感知与移动双臂协作反馈"| A
```

## 源码运行时序图

**不适用（待发布）** — 项目页 HTTP 200，标注 Open Sourced Soon!（curl 扫描）。 不编造运行脚本；代码公开后再补。

## 实验与评测

- 公众号未给具体数字，本页不引用。
- **读法：** 本页为索引级摘要，依据公众号转述的官方摘要与仓库信息整理；逐项数字与 baseline 以原文 PDF 为准。

## 与其他工作对比

- 横向索引见 [VLM 奖励评估、动作动力学与开放权重机器人智能体：具身智能小站 11-04 期 57 篇阅读坐标](../overview/embodied-station-2026-11-04-57-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

**把硬件、数据与学习流程一起设计：围绕全栈协同设计连接轮式人形硬件、手持采集、全身控制和策略训练；展示主动感知与移动双臂协作，适合系统团队检查各层之间的能力错配。**

1. 开源边界：**待发布** — 项目页 HTTP 200，标注 Open Sourced Soon!（curl 扫描）。
2. 核心机制：围绕全栈协同设计连接轮式人形硬件、手持采集、全身控制和策略训练；展示主动感知与移动双臂协作，适合系统团队检查各层之间的能力错配。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。

## 关联页面

- [embodied-data-collection-four-layers-taxonomy](../concepts/embodied-data-collection-four-layers-taxonomy.md)
- [teleoperation](../tasks/teleoperation.md)
- [imitation-learning](../methods/imitation-learning.md)
- [embodied-station-2026-11-04-57-papers-technology-map](../overview/embodied-station-2026-11-04-57-papers-technology-map.md)

## 参考来源

- [pixel_arxiv_2611_03648.md](../../sources/papers/pixel_arxiv_2611_03648.md)
- [wechat_embodied_station_57_papers_da_reward_model_failure_2026-11-04.md](../../sources/blogs/wechat_embodied_station_57_papers_da_reward_model_failure_2026-11-04.md)
- [arXiv:2611.03648](https://arxiv.org/abs/2611.03648)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2611.03648)
- [项目页](https://pixel-robot.com/pixel/)


## 一手证据核对：整机协同设计、表 I–VII 和局限

Pixel 将机体、传感、数据与模型接口联合设计并报告多任务实验；相关表把单项动作和移动操作任务分开比较。

真实结果以指定机体、感知和工具为条件；不能据全栈设计优劣保证部署安全。

- [原文核对归档](../../sources/papers/next500-20261212-rank-316.md)。
