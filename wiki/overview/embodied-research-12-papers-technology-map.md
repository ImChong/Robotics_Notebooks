---
type: overview
tags: [overview, survey, embodied-ai, technology-map, manipulation, vla, humanoid, planning]
status: complete
updated: 2026-12-22
related:
  - ../entities/paper-polyumi.md
  - ../entities/paper-beyondretarget-monocular-humanoid.md
  - ../entities/paper-rolling-wam.md
  - ../entities/paper-rapid-agentic-programming.md
  - ../entities/paper-self-adaptive-vla.md
  - ../entities/paper-propra-fingertip-anchoring.md
  - ../entities/paper-wrap-wrench-aware-assembly.md
  - ../entities/paper-adahvla.md
  - ../entities/paper-harnesspai.md
  - ../entities/paper-camp-arm-hand-motion-planning.md
  - ../entities/paper-crosssafe.md
  - ../entities/paper-echo-in-the-steps.md
  - ../methods/vla.md
  - ../tasks/teleoperation.md
  - ../tasks/manipulation.md
original:
  - ../../sources/papers/next500-20261212-rank-321.md
  - ../../sources/papers/beyondretarget_arxiv_2609_29850.md
  - ../../sources/papers/ranked-health-20261212-178.md
  - ../../sources/papers/rapid-agentic-programming_arxiv_2609_30249.md
  - ../../sources/papers/inbound200-20261212-272-paper-self-adaptive-vla.md
  - ../../sources/papers/next500-20261212-rank-325.md
  - ../../sources/papers/health-rank500-400-wrap-wrench-aware-assembly.md
  - ../../sources/papers/next500-inbound-health-20261212-167.md
  - ../../sources/papers/harnesspai_arxiv_2609_29166.md
  - ../../sources/papers/last500-inbound-health-20261212-173.md
  - ../../sources/papers/crosssafe_arxiv_2609_28984.md
  - ../../sources/papers/echo-in-the-steps_arxiv_2609_28960.md
sources:
  - ../../sources/blogs/wechat_embodied_station_12_papers_research_checklist_2026-09-26.md
summary: "具身智能小站 2026-09-26 十二篇清单阅读坐标：接触多模态采集、单目人形、滚动 WAM、agentic 程序、部署自适应 VLA、触觉锚定、多机装配、Harness 长程编排、协同臂手规划、跨本体安全过滤、人形跑酷记忆。"
---

# 具身研究清单：12 篇论文阅读坐标

> **本页定位**：为 [公众号 12 篇盘点](https://mp.weixin.qq.com/s/QltZwX6nm9x6rMc5zspjFQ) 提供横切面索引；**12/12 各有独立 `paper-*` 详情节点**，本页不替代单篇深读。

## 一句话定义

**本期主线是「采集—表征—部署—编排—安全」：PolyUMI/BeyondRetarget 补数据与动作入口，Rolling-WAM/Self-Adaptive VLA 补闭环效率与漂移，AdaHVLA/HarnessPAI/RAPID 补长程系统，Wrap/CAMP/CrossSafe/Echo 补规划与安全。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision-Language-Action | 视觉-语言-动作策略 |
| WAM | World Action Model | 联合预测未来视频与动作 |
| IL | Imitation Learning | 模仿学习 |
| VLM | Vision-Language Model | 视觉-语言模型 |
| SR | Success Rate | 任务成功率 |

## 为什么重要

采集器、轨迹重定向和执行调度会在不同阶段引入误差。换一套策略之前，先核对数据在每次转换后还保留了什么。

## 节点索引（12/12）

| # | 节点 | arXiv | 开放情况（收录时） | 原文记录 |
|---|------|-------|------|---|
| 01 | [PolyUMI](../entities/paper-polyumi.md) | 2609.29760 | **已开源** | [核对](../../sources/papers/next500-20261212-rank-321.md) |
| 02 | [BeyondRetarget](../entities/paper-beyondretarget-monocular-humanoid.md) | 2609.29850 | **已开源** | [核对](../../sources/papers/beyondretarget_arxiv_2609_29850.md) |
| 03 | [Rolling-WAM](../entities/paper-rolling-wam.md) | 2609.30247 | **已开源** | [核对](../../sources/papers/ranked-health-20261212-178.md) |
| 04 | [RAPID](../entities/paper-rapid-agentic-programming.md) | 2609.30249 | **待发布** | [核对](../../sources/papers/rapid-agentic-programming_arxiv_2609_30249.md) |
| 05 | [Self-Adaptive VLA](../entities/paper-self-adaptive-vla.md) | 2609.30092 | **待发布** | [核对](../../sources/papers/inbound200-20261212-272-paper-self-adaptive-vla.md) |
| 06 | [PROPRA](../entities/paper-propra-fingertip-anchoring.md) | 2609.29822 | **待发布** | [核对](../../sources/papers/next500-20261212-rank-325.md) |
| 07 | [Wrap](../entities/paper-wrap-wrench-aware-assembly.md) | 2609.29407 | **待发布** | [核对](../../sources/papers/health-rank500-400-wrap-wrench-aware-assembly.md) |
| 08 | [AdaHVLA](../entities/paper-adahvla.md) | 2609.29204 | **已开源** | [核对](../../sources/papers/next500-inbound-health-20261212-167.md) |
| 09 | [HarnessPAI](../entities/paper-harnesspai.md) | 2609.29166 | **已开源** | [核对](../../sources/papers/harnesspai_arxiv_2609_29166.md) |
| 10 | [CAMP](../entities/paper-camp-arm-hand-motion-planning.md) | 2609.29021 | **待发布** | [核对](../../sources/papers/last500-inbound-health-20261212-173.md) |
| 11 | [CrossSafe](../entities/paper-crosssafe.md) | 2609.28984 | **待发布** | [核对](../../sources/papers/crosssafe_arxiv_2609_28984.md) |
| 12 | [Echo in the Steps](../entities/paper-echo-in-the-steps.md) | 2609.28960 | **待发布** | [核对](../../sources/papers/echo-in-the-steps_arxiv_2609_28960.md) |

## 流程总览

```mermaid
flowchart LR
    S1["1. 采集与动作入口"] --> S2["2. 表征与闭环部署"] --> S3["3. 长程系统与编排"] --> S4["4. 规划与安全"]

    S1 --> P1["01 PolyUMI (已开源)"]
    S1 --> P2["02 BeyondRetarget (已开源)"]
    S2 --> P3["03 Rolling-WAM (已开源)"]
    S2 --> P4["05 Self-Adaptive VLA · 06 PROPRA"]
    S3 --> P5["04 RAPID · 08 AdaHVLA (已开源) · 09 HarnessPAI (已开源)"]
    S4 --> P6["07 Wrap · 10 CAMP · 11 CrossSafe · 12 Echo in the Steps"]
```

## 工程实践

PolyUMI 同时记录视觉、触觉和音频，可按首次接触时刻检查三路信号。接着在相同输入上对照重定向的关键点误差和仿真成功率，最后记录真机每次重规划的耗时与任务结果。

## 局限与边界

Rolling-WAM 表 V 中，兼容变体把规划时延从 215 ms 降至 142 ms，所选 RoboTwin 任务成功率却从 78.2% 变为 75.0%。比较部署方案时应保留这两个指标。

## 关联页面

- [VLA](../methods/vla.md) · [World Action Models](../concepts/world-action-models.md)
- [Manipulation](../tasks/manipulation.md) · [Teleoperation](../tasks/teleoperation.md)

## 参考来源

盘点文章用于确定选题和分组。索引中各篇的「原文记录」链接指向本库已通读的论文归档，版本、图表位置和适用条件见对应记录。

- [wechat_embodied_station_12_papers_research_checklist_2026-09-26.md](../../sources/blogs/wechat_embodied_station_12_papers_research_checklist_2026-09-26.md)

## 推荐继续阅读

- [VLM 与操作 11 篇地图](./vlm-manipulation-11-papers-technology-map.md)
- [VLA 部署 12 篇地图](./vla-deploy-12-papers-technology-map.md)
