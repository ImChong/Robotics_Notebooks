---
type: overview
tags: [manipulation, category-hub, survey, generative-models, diffusion-policy, imitation-learning]
status: complete
updated: 2026-09-15
summary: "T-RO 5 篇精选 · 04 生成模型综述（1 篇）— 深度生成模型在多模态机器人演示学习中的模型类型、应用与 OOD 设计。"
related:
  - ./tro-manip-5-papers-technology-map.md
  - ./tro-manip-category-03-video-pretraining.md
  - ../entities/paper-tro-manip-05-dgm-robot-learning-survey.md
  - ../methods/diffusion-policy.md
  - ../methods/behavior-cloning.md
original:
  - ../../sources/papers/tro_manip_5_papers_catalog.md
sources:
  - ../../sources/blogs/wechat_shenlan_tro_manip_5_papers_survey.md
  - ../../sources/papers/tro_manip_5_papers_catalog.md
---

# T-RO 分类 04：生成模型综述

## 一句话定义

> **分类页**：对应 T-RO 2026 操作学习精选的 **04 生成模型综述** 分组（1 篇）。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| DGM | Deep Generative Model | 深度生成模型 |
| EBM | Energy-Based Model | 能量基模型 |
| GAN | Generative Adversarial Network | 生成对抗网络 |
| OOD | Out-of-Distribution | 分布外泛化 |

## 为什么重要：核心问题

**生成模型在 LfD 里怎么选型？** 须同时看 **模型族**（EBM/扩散/GAN/流匹配）、**任务形态**（抓取/轨迹/代价）与 **OOD 泛化设计**。

## 本组论文（1 篇）

| # | 工作 | Wiki 实体 | Source |
|---|------|-----------|--------|
| 05 | DGM Robot Learning Survey | [paper-tro-manip-05-dgm-robot-learning-survey.md](../entities/paper-tro-manip-05-dgm-robot-learning-survey.md) | [source](../../sources/papers/tro_manip_survey_05_dgm_survey.md) |

## 核心原理：架构与路线图

```mermaid
flowchart TD
    Root["DGM Robot Learning Survey (LfD 生成模型选型)"]
    Root --> F["模型族: EBM / 扩散 / GAN / 流匹配"]
    Root --> T["任务形态: 抓取 / 轨迹 / 代价"]
    Root --> O["OOD 泛化设计"]
    F --> Sel["多模态机器人演示学习选型"]
    T --> Sel
    O --> Sel
```

## 工程实践与复用建议

- **使用与检索入口：** 对照本页核心机制与关联实体节点，在实际工程与实验复现中按对应具体项目与源码入口核对参数与接口边界。

## 局限与风险

- **适用边界：** 本页归纳受限于所引用原始论文、文档或开源仓库在入库时点披露的实验范围与实现公开度，跨任务/跨平台外推需补充独立验证。

## 关联页面

- [T-RO 5 篇技术地图](./tro-manip-5-papers-technology-map.md)
- [Diffusion Policy](../methods/diffusion-policy.md)
- [Diffusion Model](../concepts/diffusion-model.md)

## 参考来源

- [wechat_shenlan_tro_manip_5_papers_survey.md](../../sources/blogs/wechat_shenlan_tro_manip_5_papers_survey.md)
- [tro_manip_survey_05_dgm_survey.md](../../sources/papers/tro_manip_survey_05_dgm_survey.md)

## 推荐继续阅读

- [操作 VLA 与视频-动作架构选型](../queries/manipulation-vla-architecture-selection.md)
