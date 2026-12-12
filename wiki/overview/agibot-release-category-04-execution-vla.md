---
type: overview
tags: [agibot, vla, manipulation, category-hub, survey]
status: complete
updated: 2026-12-12
summary: "智元 2026-06 发布 · 04 语义执行基座 — GO-2 如何跨越语义规划与可执行动作之间的接口？"
related:
  - ./agibot-june-2026-release-technology-map.md
  - ./agibot-release-category-05-body-foundations.md
  - ../entities/go-2.md
  - ../methods/vla.md
  - ../entities/genie-sim-3.md
original:
  - ../../sources/blogs/wechat_embodied_ai_lab_agibot_june_2026_release.md
sources:
  - ../../sources/blogs/wechat_embodied_ai_lab_agibot_june_2026_release.md
---

# 智元发布分类 04：语义执行基座

> **分类页**：**04 语义到动作执行**；总地图见 [智元 2026-06 发布技术地图](./agibot-june-2026-release-technology-map.md)。

## 一句话定义

GO-2 位于理解任务与控制执行之间，不能替代低层运控。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision-Language-Action | 视觉-语言-动作多模态策略 |
| Sim2Real | Simulation to Real | 仿真策略迁移真机 |

## 核心问题

**语义–运动鸿沟：** 机器人「知道要做什么」与「能稳定执行」之间，视觉偏差、轨迹漂移、接触不稳如何被模型设计消化？

## 本组项目（1 个）

| # | 项目 | Wiki 实体 |
|---|------|-----------|
| 04 | GO-2 | [go-2.md](../entities/go-2.md) |

## 文内架构要点

| 模块 | 作用 |
|------|------|
| 动作思维链 | 在动作空间内生成结构化动作序列 |
| 异步双系统 | 低频规划 + 高频视觉对齐执行 |
| Benchmark | LIBERO、LIBERO-Plus、VLABench、Genie Sim 3.0 |

## 架构与路线图

```mermaid
flowchart LR
    In["语义指令与视觉观测"] --> GO2["GO-2 (语义执行基座)"]
    GO2 --> Low["低频规划 + 动作思维链 (结构化动作序列)"]
    GO2 --> High["高频视觉对齐执行"]
    Low --> Bridge["异步双系统跨越语义–运动鸿沟"]
    High --> Bridge
    Bridge --> Eval["评测: LIBERO / LIBERO-Plus / VLABench / Genie Sim 3.0"]
    Bridge --> Body["衔接身体能力底座 (BFM-2 / AGILE)"]
```

## 关联页面

- [VLA](../methods/vla.md)
- [身体能力底座](./agibot-release-category-05-body-foundations.md)

## 为什么重要

GO-2 位于理解任务与控制执行之间，不能替代低层运控。

## 核心原理

原刊 GO-2 小节把低频高层动作意图与高频视觉对齐区分开来；BFM-2 单列为运动控制底座，不能把两者视为同一个控制接口。

## 工程实践

梳理作品时按高层指令、视觉修正和低层运控三个接口记录；性能数字必须回各自官方评测。

## 局限与风险

这里只核对作者策展原文，不新增对 GO-2 真机速度、成功率或开放权重的断言。

## 参考来源

- [原文核对](../../sources/blogs/wechat_embodied_ai_lab_agibot_june_2026_release.md)
- 原刊 GO-2 小节把低频高层动作意图与高频视觉对齐区分开来；BFM-2 单列为运动控制底座，不能把两者视为同一个控制接口。

- [wechat_embodied_ai_lab_agibot_june_2026_release.md](../../sources/blogs/wechat_embodied_ai_lab_agibot_june_2026_release.md)

## 推荐继续阅读

- [GO-2 论文 arXiv:2601.11404](https://arxiv.org/abs/2601.11404)
