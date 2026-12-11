---
type: overview
tags: [overview, survey, wam, tactile, navigation, technology-map]
status: complete
updated: 2026-12-11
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

| # | 论文 | 开源 | 详情 |
|---|------|------|------|
| 01 | Agile-WAM | **待发布** | [paper-agile-wam](../entities/paper-agile-wam.md) |
| 02 | INSPECT | **已开源** | [paper-inspect-view-selection](../entities/paper-inspect-view-selection.md) |
| 03 | CoRef-GS | **已开源** | [paper-coref-gs](../entities/paper-coref-gs.md) |
| 04 | OmniMimic | **待发布** | [paper-omnimimic](../entities/paper-omnimimic.md) |
| 05 | Visual Sim-to-Real Learning for Robotic Insertion under Geometric Variations | **待发布** | [paper-rebarsim](../entities/paper-rebarsim.md) |
| 06 | ParticleSplat | **待发布** | [paper-particlesplat](../entities/paper-particlesplat.md) |
| 07 | Predict Before You Deploy | **已开源** | [paper-prede](../entities/paper-prede.md) |
| 08 | ViLoMan | **待发布** | [paper-viloman](../entities/paper-viloman.md) |
| 09 | Learning Safe Humanoid Navigation from Reduced Order Models | **待发布** | [paper-rom-nav](../entities/paper-rom-nav.md) |
| 10 | ULOHA | **待发布** | [paper-uloha](../entities/paper-uloha.md) |

## 核心原理与路线架构图

```mermaid
flowchart TD
    Root["接触–世界模型–系统闭环 (10 篇)"] --> Deep["深读: Agile-WAM (触觉世界–动作模型)"]
    Root --> Follow["跟进: INSPECT (主动视角) / CoRef-GS (多智能体 GS)"]
    Root --> Skim["扫读其余 7 篇"]
    Skim --> WAM["仿真与 WAM 量化: ParticleSplat / Predict Before You Deploy / Visual Sim-to-Real Insertion"]
    Skim --> Sys["运动与系统部署: OmniMimic / ViLoMan / RoM 安全人形导航 / ULOHA 水下双臂"]
```

## 工程实践

- **区分已开源代码入口：** 本期 10 篇中 INSPECT、CoRef-GS 与 Predict Before You Deploy 已开源，Agile-WAM 与其余 6 篇截至入库时尚待发布；算法复用与局部实测建议优先跟进已开源项目。
- **跨传感器/尺度对齐：** 涉及触觉 WAM、降阶模型安全导航（RoM）和 Sim2Real 插入时，需同步关注各硬件平台与标定前提。

## 局限与边界

- **索引定位：** 本页梳理自 2026-09-18 公众号盘点索引，各篇实验细节与完整论文核对见对应 `paper-*` 实体页；来源侧未保存公众号全文原文归档。

## 关联页面

- [world-action-models](../concepts/world-action-models.md)
- [sim2real](../concepts/sim2real.md)
- [loco-manipulation](../tasks/loco-manipulation.md)
- [Agile-WAM](../entities/paper-agile-wam.md)

## 参考来源

- [wechat_embodied_station_10_papers_contact_wm_2026-09-18.md](../../sources/blogs/wechat_embodied_station_10_papers_contact_wm_2026-09-18.md)

## 推荐继续阅读

- [INSPECT](../entities/paper-inspect-view-selection.md)
- [CoRef-GS](../entities/paper-coref-gs.md)
- [Predict Before You Deploy](../entities/paper-prede.md)
