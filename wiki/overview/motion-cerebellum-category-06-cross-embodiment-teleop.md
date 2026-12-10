---
type: overview
tags: [motion-cerebellum, humanoid, category-hub, survey, cross-embodiment-teleop]
status: complete
updated: 2026-12-10
summary: "运动小脑 64 篇长文 · F 跨本体与遥操作（5 篇）— 跨本体等站位。"
original: ../../sources/blogs/wechat_embodied_ai_lab_humanoid_motion_cerebellum_survey.md
sources:
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_motion_cerebellum_survey.md
  - ../../sources/papers/motion_cerebellum_64_catalog.md
related:
  - ./humanoid-motion-cerebellum-technology-map.md
  - ../entities/paper-any2any-cross-embodiment-wbt.md
  - ../entities/paper-twist.md
  - ../entities/paper-twist2.md
  - ../entities/paper-loco-manip-08-x-op.md
---

# 运动小脑分类 F：跨本体与遥操作

> **分类页**：对应 [具身智能研究室 · 运动小脑 64 篇长文](https://mp.weixin.qq.com/s/Kx9myecE1Z0eGqOapoqQnA) 的 **F 跨本体与遥操作** 分组；总地图见 [运动小脑技术地图](./humanoid-motion-cerebellum-technology-map.md)。

## 一句话定义

**运动小脑分类 F：跨本体与遥操作**：运动小脑 64 篇长文 · F 跨本体与遥操作（5 篇）— 跨本体等站位。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制层 |
| RL | Reinforcement Learning | 通过与环境交互学习策略的范式 |
| VLA | Vision-Language-Action | 上层策略调用身体 API 的典型形态 |

## 为什么重要

- 为运动小脑分类 F：跨本体与遥操作研究与工程实践提供明确的方法基线、系统边界与可复现参考。
- 与知识库中相关控制、表征及评测体系交叉印证，便于横向比较优劣与适用前提。

## 核心机制

运动小脑 64 篇长文 · F 跨本体与遥操作（5 篇）— 跨本体等站位。

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

## 核心问题

跨本体：把预训练 whole-body tracker 迁到新身体。输入是源机器人或人体动作和目标机器人形态；实现上学习跨本体运动迁移，把动作意图、接触和根部运动转成目标机器人可跟踪轨迹；重点是减少每换一台机器人就重新整理数据的成本。

## 本组论文（5 篇）

| # | 工作 | Wiki 实体 | Source |
|---|------|-----------|--------|
| 42 | Any2Any | [paper-any2any-cross-embodiment-wbt.md](../entities/paper-any2any-cross-embodiment-wbt.md) | [catalog](../../sources/papers/motion_cerebellum_64_catalog.md) |
| 43 | TWIST | [paper-twist.md](../entities/paper-twist.md) | [catalog](../../sources/papers/motion_cerebellum_64_catalog.md) |
| 44 | TWIST2 | [paper-twist2.md](../entities/paper-twist2.md) | [catalog](../../sources/papers/motion_cerebellum_64_catalog.md) |
| 45 | X-OP | [paper-loco-manip-08-x-op.md](../entities/paper-loco-manip-08-x-op.md) | [catalog](../../sources/papers/motion_cerebellum_64_catalog.md) |
| 46 | CLOT | [paper-amp-survey-16-clot.md](../entities/paper-amp-survey-16-clot.md) | [catalog](../../sources/papers/motion_cerebellum_64_catalog.md) |

## 架构与路线图

```mermaid
flowchart LR
    IN["输入 (源机器人或人体动作 + 目标机器人形态)"]
    TRANS["跨本体运动迁移 (动作意图 / 接触 / 根部运动映射)"]
    WBT["预训练 Whole-Body Tracker 迁至新身体"]
    WORK["代表工作 (Any2Any / TWIST / TWIST2 / X-OP / CLOT)"]
    OUT["目标机器人可跟踪轨迹与低成本跨机遥操作"]

    IN --> TRANS
    TRANS --> WBT
    WBT --> WORK
    WORK --> OUT
```

## 局限与风险

- 相关定量指标与泛化边界均取决于原始论文、官方文档或公开数据集设定。
- 开源状态、许可协议或实验覆盖范围未标明处需在工程接入前进一步核验。

## 关联页面

- [运动小脑技术地图](./humanoid-motion-cerebellum-technology-map.md)
- [人形 RL 身体系统栈](./humanoid-rl-motion-control-body-system-stack.md)

## 参考来源

- [wechat_embodied_ai_lab_humanoid_motion_cerebellum_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_motion_cerebellum_survey.md)
- [motion_cerebellum_64_catalog.md](../../sources/papers/motion_cerebellum_64_catalog.md)

## 推荐继续阅读

- [Loco-Manip 8 篇技术地图](./loco-manip-8-papers-technology-map.md)
