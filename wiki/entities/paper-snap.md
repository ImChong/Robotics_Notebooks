---
type: entity
project_id: snap
tags:
  - paper
  - mobile-manipulation
  - navigation
status: complete
updated: 2026-11-04
arxiv: "2611.03498"
project: https://snap-navigation.github.io/
related:
  - ../tasks/vision-language-navigation.md
  - ../tasks/locomotion.md
  - ../tasks/manipulation.md
  - ../overview/embodied-station-2026-11-04-57-papers-technology-map.md
sources:
  - ../../sources/papers/snap_arxiv_2611_03498.md
  - ../../sources/sites/snap.md
  - ../../sources/blogs/wechat_embodied_station_57_papers_da_reward_model_failure_2026-11-04.md
summary: "SNAP（arXiv:2611.03498）：以语义鸟瞰图统一表示地形与动态障碍，学习人群避让和语义通行；部署到四足机器人，关注随人流变化调整速度，同时遵守可通行区域约束。"
original:
  - ../../sources/papers/last500-20261212-rank-607.md
---

# SNAP（arXiv:2611.03498）

**SNAP**（*SNAP: Semantic Navigation Among Pedestrians*，[arXiv:2611.03498](https://arxiv.org/abs/2611.03498)，[项目页](https://snap-navigation.github.io/)）来自 [具身智能小站 2026-11-04 盘点](../../sources/blogs/wechat_embodied_station_57_papers_da_reward_model_failure_2026-11-04.md)，属「移动操作与导航」组。

## 一句话定义

**以语义鸟瞰图统一表示地形与动态障碍，学习人群避让和语义通行；部署到四足机器人，关注随人流变化调整速度，同时遵守可通行区域约束。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SNAP | SNAP: Semantic Navigation Among Pedestrians | 本文方法 / 基准的简称 |

## 工程实践

两个实验分别控制速度和人数，不能用模拟成功率替代拥挤行人环境的安全证明。

## 局限与风险

两个实验分别控制速度和人数，不能用模拟成功率替代拥挤行人环境的安全证明。

## 为什么重要

- 在人群与语义地形之间导航。
- 开源结论：**项目页未列 GitHub**（步骤 2.5，2026-11-04）。项目页 HTTP 200，未见 GitHub 链接或 coming soon 字样。
- 同期同组工作见 [VLM 奖励评估、动作动力学与开放权重机器人智能体：具身智能小站 11-04 期 57 篇阅读坐标](../overview/embodied-station-2026-11-04-57-papers-technology-map.md)。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2611.03498](https://arxiv.org/abs/2611.03498) |
| **开源** | **项目页未列 GitHub** |
| **要点** | 以语义鸟瞰图统一表示地形与动态障碍，学习人群避让和语义通行；部署到四足机器人，关注随人流变化调整速度，同时遵守可通行区域约束。 |
| **文内指标** | 公众号未给具体数字，本页不引用。 |

### 方法流程图

```mermaid
flowchart LR
    A["地形与动态行人感知"] --> B["构建统一语义鸟瞰图 (BEV)"]
    B --> C["学习人群避让与语义通行策略"]
    C --> D["四足机器人调速导航 (遵守可通行区域约束)"]
```

## 源码运行时序图

**不适用（项目页未列 GitHub）** — 项目页 HTTP 200，未见 GitHub 链接或 coming soon 字样。 不编造运行脚本；代码公开后再补。

## 实验与评测

- 公众号未给具体数字，本页不引用。
- **读法：** 本页为索引级摘要，依据公众号转述的官方摘要与仓库信息整理；逐项数字与 baseline 以原文 PDF 为准。

## 与其他工作对比

- 横向索引见 [VLM 奖励评估、动作动力学与开放权重机器人智能体：具身智能小站 11-04 期 57 篇阅读坐标](../overview/embodied-station-2026-11-04-57-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

**在人群与语义地形之间导航：以语义鸟瞰图统一表示地形与动态障碍，学习人群避让和语义通行；部署到四足机器人，关注随人流变化调整速度，同时遵守可通行区域约束。**

1. 开源边界：**项目页未列 GitHub** — 项目页 HTTP 200，未见 GitHub 链接或 coming soon 字样。
2. 核心机制：以语义鸟瞰图统一表示地形与动态障碍，学习人群避让和语义通行；部署到四足机器人，关注随人流变化调整速度，同时遵守可通行区域约束。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。

## 关联页面

- [vision-language-navigation](../tasks/vision-language-navigation.md)
- [locomotion](../tasks/locomotion.md)
- [manipulation](../tasks/manipulation.md)
- [embodied-station-2026-11-04-57-papers-technology-map](../overview/embodied-station-2026-11-04-57-papers-technology-map.md)

## 参考来源

- [snap_arxiv_2611_03498.md](../../sources/papers/snap_arxiv_2611_03498.md)
- [wechat_embodied_station_57_papers_da_reward_model_failure_2026-11-04.md](../../sources/blogs/wechat_embodied_station_57_papers_da_reward_model_failure_2026-11-04.md)
- [arXiv:2611.03498](https://arxiv.org/abs/2611.03498)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2611.03498)
- [项目页](https://snap-navigation.github.io/)


## 一手证据核对：正文表 3、附录表 4–5；全文 v1

固定 13 名模拟行人时，作者报告行人速度从 0.5 升至 1.3 m/s，导航成功率从 84.43% 降至 45.20%；另一组在 0.5–0.8 m/s 采样下另测人数效应。

两个实验分别控制速度和人数，不能用模拟成功率替代拥挤行人环境的安全证明。

- [原文核对归档](../../sources/papers/last500-20261212-rank-607.md)。
