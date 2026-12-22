---
type: overview
tags: [overview, survey, embodied-ai, technology-map, wam, evaluation, safe-rl]
status: complete
updated: 2026-12-22
related:
  - ../entities/paper-roborecover.md
  - ../entities/paper-streaming-wam.md
  - ../entities/paper-copre-proprioceptive-contact.md
  - ../entities/paper-tactilestep.md
  - ../entities/paper-actgaze.md
  - ../entities/paper-bkmbd-koopman-diffusion.md
  - ../entities/paper-keygen.md
  - ../entities/paper-deltawam.md
  - ../entities/paper-streaming-rl-continual-robotics.md
  - ../entities/paper-knowbody.md
  - ../entities/paper-robot-group-joining.md
  - ../entities/paper-s2c-safety-filtered-rl.md
  - ../methods/vla.md
  - ../methods/generative-world-models.md
original:
  - ../../sources/papers/roborecover_arxiv_2609_28952.md
  - ../../sources/papers/health-next200-130-streaming-wam.md
  - ../../sources/papers/inbound-next200-089-paper-copre-proprioceptive-contact.md
  - ../../sources/papers/tactilestep_arxiv_2609_28959.md
  - ../../sources/papers/actgaze_arxiv_2609_28955.md
  - ../../sources/papers/next500-inbound-health-20261212-177.md
  - ../../sources/papers/next-inbound-health-20261212-229.md
  - ../../sources/papers/deltawam_arxiv_2609_28811.md
  - ../../sources/papers/streaming_rl_continual_robotics_arxiv_2609_28807.md
  - ../../sources/papers/next500-20261212-rank-268.md
  - ../../sources/papers/health-rank500-347-robot-group-joining.md
  - ../../sources/papers/s2c_safety_filtered_rl_arxiv_2609_27312.md
sources:
  - ../../sources/blogs/wechat_embodied_station_12_papers_recover_wam_2026-09-27.md
summary: "具身智能小站 2026-09-27 十二篇清单：失败恢复评测、异步 WAM、本体接触、足底触觉、注视干预、Koopman 扩散规划、KeyGen、DeltaWAM、Streaming RL 分析、KnowBody、社交加入、S2C 安全 RL。"
---

# 具身研究清单：12 篇（恢复 / WAM / 安全）阅读坐标

> **本页定位**：为 [公众号 12 篇盘点](https://mp.weixin.qq.com/s/RL232xWbXrs1XgNlFO3kdA) 提供横切面索引；**12/12 各有独立 `paper-*` 详情节点**。

## 一句话定义

**本期主线是「出错之后怎么办 + 推理慢时怎么动 + 身体/接触/安全怎么补」：RoboRecover 改评测起点，Streaming-WAM/DeltaWAM 改 WAM 节拍，CoPRE/TactileStep/ActGaze 改 sensing，KeyGen/KnowBody 改条件化，Streaming RL/S2C 改持续与安全训练。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 联合预测未来观测与动作 |
| VLA | Vision-Language-Action | 视觉-语言-动作策略 |
| SR | Success Rate | 任务成功率 |
| RL | Reinforcement Learning | 强化学习 |

## 为什么重要

一次失败可能来自偏差后不会纠正、推理来不及，或接触未被检测。三种原因对应不同评测起点。

## 节点索引（12/12）

| # | 节点 | arXiv | 开放情况（收录时） | 原文记录 |
|---|------|-------|------|---|
| 01 | [RoboRecover](../entities/paper-roborecover.md) | 2609.28952 | **已开源** | [核对](../../sources/papers/roborecover_arxiv_2609_28952.md) |
| 02 | [Streaming-WAM](../entities/paper-streaming-wam.md) | 2609.28927 | **已开源** | [核对](../../sources/papers/health-next200-130-streaming-wam.md) |
| 03 | [CoPRE](../entities/paper-copre-proprioceptive-contact.md) | 2609.27381 | 待核实 | [核对](../../sources/papers/inbound-next200-089-paper-copre-proprioceptive-contact.md) |
| 04 | [TactileStep](../entities/paper-tactilestep.md) | 2609.28959 | 待发布 | [核对](../../sources/papers/tactilestep_arxiv_2609_28959.md) |
| 05 | [ActGaze](../entities/paper-actgaze.md) | 2609.28955 | 待发布 | [核对](../../sources/papers/actgaze_arxiv_2609_28955.md) |
| 06 | [BK-MBD](../entities/paper-bkmbd-koopman-diffusion.md) | 2609.28920 | 待发布 | [核对](../../sources/papers/next500-inbound-health-20261212-177.md) |
| 07 | [KeyGen](../entities/paper-keygen.md) | 2609.28818 | 待发布 | [核对](../../sources/papers/next-inbound-health-20261212-229.md) |
| 08 | [DeltaWAM](../entities/paper-deltawam.md) | 2609.28811 | **已开源** | [核对](../../sources/papers/deltawam_arxiv_2609_28811.md) |
| 09 | [Streaming RL 分析](../entities/paper-streaming-rl-continual-robotics.md) | 2609.28807 | **已开源** | [核对](../../sources/papers/streaming_rl_continual_robotics_arxiv_2609_28807.md) |
| 10 | [KnowBody](../entities/paper-knowbody.md) | 2609.28530 | **已开源** | [核对](../../sources/papers/next500-20261212-rank-268.md) |
| 11 | [Robot Group Joining](../entities/paper-robot-group-joining.md) | 2609.28467 | 待发布 | [核对](../../sources/papers/health-rank500-347-robot-group-joining.md) |
| 12 | [S2C](../entities/paper-s2c-safety-filtered-rl.md) | 2609.27312 | 待发布 | [核对](../../sources/papers/s2c_safety_filtered_rl_arxiv_2609_27312.md) |

## 流程总览

```mermaid
flowchart LR
    Theme["恢复 / WAM / 安全 12 篇主线"]
    Eval["失败恢复评测起点"]
    WAM["WAM 节拍与规划"]
    Sense["本体 / 触觉 / 注视感知"]
    Cond["条件化与社交交互"]
    Train["持续与安全训练"]

    Theme --> Eval
    Theme --> WAM
    Theme --> Sense
    Theme --> Cond
    Theme --> Train

    Eval --> E1["01 RoboRecover (已开源)"]
    WAM --> W1["02 Streaming-WAM (已开源)"]
    WAM --> W2["08 DeltaWAM (已开源)"]
    WAM --> W3["06 BK-MBD (Koopman 扩散规划)"]
    Sense --> S1["03 CoPRE · 04 TactileStep · 05 ActGaze"]
    Cond --> C1["07 KeyGen · 10 KnowBody (已开源) · 11 Robot Group Joining"]
    Train --> T1["09 Streaming RL 分析 (已开源) · 12 S2C 安全滤波 RL"]
```

## 工程实践

按 RoboRecover 的动作前缀固定偏差起点，分别统计从头成功和偏差后恢复。对同一批回放加上观测、动作提交和接触事件时间戳，检查恢复动作是否及时执行。

## 局限与边界

Streaming-WAM 图 3 中的 4.58 s 和 5.38 s 是两种方案的回合用时。CoPre 图 4 的弱接触召回率描述检测能力。两者都不能直接换算成策略恢复率。

## 关联页面

- [VLA](../methods/vla.md) · [Generative World Models](../methods/generative-world-models.md)
- [Manipulation](../tasks/manipulation.md)

## 参考来源

盘点文章用于确定选题和分组。索引中各篇的「原文记录」链接指向本库已通读的论文归档，版本、图表位置和适用条件见对应记录。

- [公众号 12 篇归档](../../sources/blogs/wechat_embodied_station_12_papers_recover_wam_2026-09-27.md)

## 推荐继续阅读

- [具身研究 12 篇（采集/部署）技术地图](./embodied-research-12-papers-technology-map.md) — 同期另一批 12 篇清单
