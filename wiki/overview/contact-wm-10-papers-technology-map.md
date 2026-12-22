---
type: overview
tags: [overview, survey, wam, tactile, navigation, technology-map]
status: complete
updated: 2026-12-22
related:
  - ../entities/paper-agile-wam.md
  - ../entities/paper-inspect-view-selection.md
  - ../entities/paper-coref-gs.md
  - ../entities/paper-omnimimic.md
  - ../entities/paper-rebarsim.md
  - ../entities/paper-particlesplat.md
  - ../entities/paper-prede.md
  - ../entities/paper-viloman.md
  - ../entities/paper-rom-nav.md
  - ../entities/paper-uloha.md
  - ../concepts/world-action-models.md
  - ../concepts/sim2real.md
original:
  - ../../sources/papers/agile_wam_arxiv_2609_20761.md
  - ../../sources/papers/inspect_arxiv_2609_20615_fulltext_audit_20261212.md
  - ../../sources/papers/inbound-health-200-r192-paper-coref-gs.md
  - ../../sources/papers/inbound200-20261212-253-paper-omnimimic.md
  - ../../sources/papers/next500-20261212-rank-335.md
  - ../../sources/papers/particlesplat_arxiv_2609_19463.md
  - ../../sources/papers/next500-20261212-rank-323.md
  - ../../sources/papers/health_20261212_rank_135_2609_19340.md
  - ../../sources/papers/health-next200-123-rom-nav.md
  - ../../sources/papers/last500-20261212-rank-664.md
sources:
  - ../../sources/blogs/wechat_embodied_station_10_papers_contact_wm_2026-09-18.md
  - ../../sources/raw/wechat_embodied_station_10_papers_contact_wm_2026-09-18.md
summary: "具身智能小站 2026-09-18 十篇盘点：触觉 WAM、主动视角、多智能体 GS、四足、Sim2Real、3D 粒子、WAM 量化、人形 loco-manip、导航与水下双臂。"
---

# 接触–世界模型–系统：10 篇论文阅读坐标

> **本页定位**：为 [具身智能小站 · 10 篇盘点](https://mp.weixin.qq.com/s/ZyBwPHSqq2nBghtdJ8y80A)（2026-09-18）提供按阅读优先级组织的索引。

## 一句话定义（观点）

**接触丰富操控不只靠看得更清——触觉动力学、主动视角、跨智能体场景理解与 Sim2Real/部署评测需在同一闭环里读。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World-Action Model | 联合未来观测与动作 |
| GS | Gaussian Splatting | 高斯溅射场景表示 |
| RoM | Reduced Order Model | 降阶动力学模型 |
| Sim2Real | Simulation to Real | 仿真到真机迁移 |

## 为什么重要与阅读档位

- 将 2026-09-18 公众号盘点的 10 篇工作按「触觉 WAM（深读 Agile-WAM）→ 主动视角与多智能体 GS（跟进 INSPECT / CoRef-GS）→ 仿真、量化与全身/水下部署（扫读）」分级组织，突出视觉之外的接触、视角和系统约束。

1. **深读：** [Agile-WAM](../entities/paper-agile-wam.md)
2. **跟进：** [INSPECT](../entities/paper-inspect-view-selection.md)、[CoRef-GS](../entities/paper-coref-gs.md)
3. **扫读：** 其余 7 篇（见下表）

## 完整索引

| # | 论文 | 开放情况（收录时） | 详情 | 原文记录 |
|---|------|------|------|---|
| 01 | Agile-WAM | **待发布** | [paper-agile-wam](../entities/paper-agile-wam.md) | [2609.20761](../../sources/papers/agile_wam_arxiv_2609_20761.md) |
| 02 | INSPECT | **已开源** | [paper-inspect-view-selection](../entities/paper-inspect-view-selection.md) | [2609.20615](../../sources/papers/inspect_arxiv_2609_20615_fulltext_audit_20261212.md) |
| 03 | CoRef-GS | **已开源** | [paper-coref-gs](../entities/paper-coref-gs.md) | [2609.20586](../../sources/papers/inbound-health-200-r192-paper-coref-gs.md) |
| 04 | OmniMimic | **待发布** | [paper-omnimimic](../entities/paper-omnimimic.md) | [2609.20566](../../sources/papers/inbound200-20261212-253-paper-omnimimic.md) |
| 05 | Visual Sim-to-Real Learning for Robotic Insertion under Geometric Variations | **待发布** | [paper-rebarsim](../entities/paper-rebarsim.md) | [2609.20477](../../sources/papers/next500-20261212-rank-335.md) |
| 06 | ParticleSplat | **待发布** | [paper-particlesplat](../entities/paper-particlesplat.md) | [2609.19463](../../sources/papers/particlesplat_arxiv_2609_19463.md) |
| 07 | Predict Before You Deploy | **已开源** | [paper-prede](../entities/paper-prede.md) | [2609.19441](../../sources/papers/next500-20261212-rank-323.md) |
| 08 | ViLoMan | **待发布** | [paper-viloman](../entities/paper-viloman.md) | [2609.19340](../../sources/papers/health_20261212_rank_135_2609_19340.md) |
| 09 | Learning Safe Humanoid Navigation from Reduced Order Models | **待发布** | [paper-rom-nav](../entities/paper-rom-nav.md) | [2609.19272](../../sources/papers/health-next200-123-rom-nav.md) |
| 10 | ULOHA | **待发布** | [paper-uloha](../entities/paper-uloha.md) | [2609.19200](../../sources/papers/last500-20261212-rank-664.md) |

## 核心原理与路线架构图

```mermaid
flowchart TD
    Root["接触–世界模型–系统闭环 (10 篇)"] --> Deep["深读: Agile-WAM (触觉世界–动作模型)"]
    Root --> Follow["跟进: INSPECT (主动视角) / CoRef-GS (多智能体 GS)"]
    Root --> Skim["扫读其余 7 篇"]
    Skim --> WAM["仿真与 WAM 量化: ParticleSplat / Predict Before You Deploy / Visual Sim-to-Real Insertion"]
    Skim --> Sys["运动与系统部署: OmniMimic / ViLoMan / RoM 安全人形导航 / ULOHA 水下双臂"]
```

## 为什么重要

主动观察、场景配准和触觉反馈各自对应一次不同的决策。先判断错误出在看不到目标、定位不准还是接触之后。

## 工程实践

INSPECT 用 22 个设备布局、每个布局 6 个初始视角构成 132 组匹配试验。复查时保持布局不变，只换视角，再用 CoRef-GS 的地图配准与语义定位两组指标检查坐标和目标是否同时正确。

## 局限与边界

视角是否提供可验证证据、地图对齐误差和最终操作成功率要分别报告。即使目标可见，触觉策略仍可能在首次接触后失败。

## 关联页面

- [world-action-models](../concepts/world-action-models.md)
- [sim2real](../concepts/sim2real.md)
- [loco-manipulation](../tasks/loco-manipulation.md)
- [Agile-WAM](../entities/paper-agile-wam.md)

## 参考来源

盘点文章用于确定选题和分组。索引中各篇的「原文记录」链接指向本库已通读的论文归档，版本、图表位置和适用条件见对应记录。

- [wechat_embodied_station_10_papers_contact_wm_2026-09-18.md](../../sources/blogs/wechat_embodied_station_10_papers_contact_wm_2026-09-18.md)

## 推荐继续阅读

- [INSPECT](../entities/paper-inspect-view-selection.md)
- [CoRef-GS](../entities/paper-coref-gs.md)
- [Predict Before You Deploy](../entities/paper-prede.md)
