---
type: overview
tags: [loco-manipulation, whole-body-control, category-hub, survey, command-space]
status: complete
updated: 2026-12-10
summary: "Loco-Manip 8 篇周报 · 03 命令空间与控制器（2 篇）— 多源数据如何落到解耦命令（VAIC）与多模态统一 WBC（M3imic）？"
original: ../../sources/papers/loco_manip_survey_05_vaic.md
sources:
  - ../../sources/blogs/wechat_embodied_ai_lab_loco_manip_8_papers_survey.md
  - ../../sources/papers/loco_manip_8_papers_catalog.md
  - ../../sources/papers/loco_manip_survey_05_vaic.md
related:
  - ./loco-manip-8-papers-technology-map.md
  - ./loco-manip-category-02-synthetic-data.md
  - ./loco-manip-category-04-contact-teleop.md
  - ./bfm-41-papers-technology-map.md
  - ../entities/paper-loco-manip-05-vaic.md
  - ../entities/paper-loco-manip-06-m3imic.md
---

# Loco-Manip 分类 03：命令空间与控制器

> **分类页**：对应 [具身智能研究室 · Loco-Manip 8 篇周报](https://mp.weixin.qq.com/s/Ez87ljBYmCyIpLKjMjEyaQ) 的 **03 命令空间与控制器** 分组；总地图见 [Loco-Manip 8 篇技术地图](./loco-manip-8-papers-technology-map.md)。

## 一句话定义

**Loco-Manip 分类 03：命令空间与控制器**：Loco-Manip 8 篇周报 · 03 命令空间与控制器（2 篇）— 多源数据如何落到解耦命令（VAIC）与多模态统一 WBC（M3imic）？

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制层 |
| VLA | Vision-Language-Action | 视觉-语言-动作多模态策略 |
| BFM | Behavior Foundation Model | 可复用、可适配的全身行为基座 |

## 为什么重要

- **研究与工程定位：** Loco-Manip 8 篇周报 · 03 命令空间与控制器（2 篇）— 多源数据如何落到解耦命令（VAIC）与多模态统一 WBC（M3imic）？
- **知识网络作用：** 补充同类方法、系统边界与选型证据，支撑下游控制器或系统集成设计。

## 核心机制

Loco-Manip 8 篇周报 · 03 命令空间与控制器（2 篇）— 多源数据如何落到解耦命令（VAIC）与多模态统一 WBC（M3imic）？

```mermaid
flowchart LR
    A["输入观测/条件信号"] --> B["核心建模与策略/估计模块"]
    B --> C["输出控制动作/状态估计"]
```

## 工程实践

- 在工程复现与系统集成中需明确实时预算、硬件接口/仿真环境版本与安全保护阈值，并按目标平台标定关键超参。

## 核心问题

**数据入口变多之后，命令接口是否成为瓶颈？** 参考轨迹过密会绑死策略；命令过粗则无法表达物体交互阶段。须设计 **解耦命令** 或 **多模态 latent 命令空间**，再由统一 WBC 执行。

## 本组论文（2 篇）

| # | 工作 | Wiki 实体 | Source |
|---|------|-----------|--------|
| 05 | VAIC | [paper-loco-manip-05-vaic.md](../entities/paper-loco-manip-05-vaic.md) | [source](../../sources/papers/loco_manip_survey_05_vaic.md) |
| 06 | M3imic | [paper-loco-manip-06-m3imic.md](../entities/paper-loco-manip-06-m3imic.md) | [source](../../sources/papers/loco_manip_survey_06_m3imic.md) |

## 架构与路线图

```mermaid
flowchart LR
    DATA["多源数据入口 (遥操作 / 人类视频 / 仿真数据)"]
    BOT["接口瓶颈 (过密绑死策略 vs 过粗丢失交互阶段)"]
    VAIC["VAIC (解耦命令设计)"]
    M3["M3imic (多模态 latent 命令空间)"]
    WBC["统一 WBC 全身控制层"]
    EXEC["人形 Loco-Manip 执行"]

    DATA --> BOT
    BOT --> VAIC
    BOT --> M3
    VAIC --> WBC
    M3 --> WBC
    WBC --> EXEC
```

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- [Whole-Body Control](../concepts/whole-body-control.md)
- [BFM 技术地图](./bfm-41-papers-technology-map.md)
- [触觉与跨本体遥操作](./loco-manip-category-04-contact-teleop.md)

## 参考来源

- [wechat_embodied_ai_lab_loco_manip_8_papers_survey.md](../../sources/blogs/wechat_embodied_ai_lab_loco_manip_8_papers_survey.md)
- [loco_manip_8_papers_catalog.md](../../sources/papers/loco_manip_8_papers_catalog.md)
- [loco_manip_survey_05_vaic](../../sources/papers/loco_manip_survey_05_vaic.md)

## 推荐继续阅读

- [M3imic 代码](https://github.com/Renforce-Dynamics/MultiModalWBC)
