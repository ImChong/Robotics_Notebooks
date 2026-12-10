---
type: overview
tags: [motion-cerebellum, humanoid, category-hub, survey, wbt-base]
status: complete
updated: 2026-12-10
summary: "运动小脑 64 篇长文 · D 全身跟踪基座（13 篇）— 跟踪策略等站位。"
original: ../../sources/papers/motion_cerebellum_survey_34_stubborn.md
sources:
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_motion_cerebellum_survey.md
  - ../../sources/papers/motion_cerebellum_64_catalog.md
  - ../../sources/papers/motion_cerebellum_survey_34_stubborn.md
related:
  - ./humanoid-motion-cerebellum-technology-map.md
  - ../entities/paper-hrl-stack-12-omnitrack.md
  - ../methods/beyondmimic.md
  - ../entities/nvidia-sonic.md
  - ../entities/holomotion.md
---

# 运动小脑分类 D：全身跟踪基座

> **分类页**：对应 [具身智能研究室 · 运动小脑 64 篇长文](https://mp.weixin.qq.com/s/Kx9myecE1Z0eGqOapoqQnA) 的 **D 全身跟踪基座** 分组；总地图见 [运动小脑技术地图](./humanoid-motion-cerebellum-technology-map.md)。

## 一句话定义

**运动小脑分类 D：全身跟踪基座**：运动小脑 64 篇长文 · D 全身跟踪基座（13 篇）— 跟踪策略等站位。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制层 |
| RL | Reinforcement Learning | 通过与环境交互学习策略的范式 |
| VLA | Vision-Language-Action | 上层策略调用身体 API 的典型形态 |

## 为什么重要

- **研究与工程定位：** 运动小脑 64 篇长文 · D 全身跟踪基座（13 篇）— 跟踪策略等站位。
- **知识网络作用：** 补充同类方法、系统边界与选型证据，支撑下游控制器或系统集成设计。

## 核心机制

运动小脑 64 篇长文 · D 全身跟踪基座（13 篇）— 跟踪策略等站位。

```mermaid
flowchart LR
    A["输入观测/条件信号"] --> B["核心建模与策略/估计模块"]
    B --> C["输出控制动作/状态估计"]
```

## 工程实践

- 在工程复现与系统集成中需明确实时预算、硬件接口/仿真环境版本与安全保护阈值，并按目标平台标定关键超参。

## 核心问题

跟踪策略：物理一致参考让 tracking 更稳。输入是参考运动和物理一致性约束；实现上先修正参考轨迹，让接触、速度和根部运动更符合动力学，再训练跟踪策略；重点是让策略学到的不是几何姿态，而是物理可执行动作。

## 本组论文（13 篇）

| # | 工作 | Wiki 实体 | Source |
|---|------|-----------|--------|
| 25 | OmniTrack | [paper-hrl-stack-12-omnitrack.md](../entities/paper-hrl-stack-12-omnitrack.md) | [catalog](../../sources/papers/motion_cerebellum_64_catalog.md) |
| 26 | BeyondMimic | [beyondmimic.md](../methods/beyondmimic.md) | [catalog](../../sources/papers/motion_cerebellum_64_catalog.md) |
| 27 | SONIC | [sonic-motion-tracking.md](../entities/nvidia-sonic.md) | [catalog](../../sources/papers/motion_cerebellum_64_catalog.md) |
| 28 | HoloMotion-1 | [holomotion.md](../entities/holomotion.md) | [catalog](../../sources/papers/motion_cerebellum_64_catalog.md) |
| 29 | HumanoidGPT | [paper-humanoid-gpt.md](../entities/paper-humanoid-gpt.md) | [catalog](../../sources/papers/motion_cerebellum_64_catalog.md) |
| 30 | LIMMT | [limmt-gqs-motion-curation.md](../methods/limmt-gqs-motion-curation.md) | [catalog](../../sources/papers/motion_cerebellum_64_catalog.md) |
| 31 | M3imic | [paper-loco-manip-06-m3imic.md](../entities/paper-loco-manip-06-m3imic.md) | [catalog](../../sources/papers/motion_cerebellum_64_catalog.md) |
| 32 | RGMT | [paper-hrl-stack-14-robust-and-generalized-humanoid-moti.md](../entities/paper-hrl-stack-14-robust-and-generalized-humanoid-moti.md) | [catalog](../../sources/papers/motion_cerebellum_64_catalog.md) |
| 33 | Any2Track | [any2track.md](../methods/any2track.md) | [catalog](../../sources/papers/motion_cerebellum_64_catalog.md) |
| 34 | Stubborn | [paper-motion-cerebellum-stubborn.md](../entities/paper-motion-cerebellum-stubborn.md) | [catalog](../../sources/papers/motion_cerebellum_survey_34_stubborn.md) |
| 35 | ConstrainedMimic | [paper-motion-cerebellum-constrainedmimic.md](../entities/paper-motion-cerebellum-constrainedmimic.md) | [catalog](../../sources/papers/motion_cerebellum_survey_35_constrainedmimic.md) |
| 36 | SafeWBC（`arXiv:2605.25546`；`dyroshumanoid/safeWBC`） | [paper-motion-cerebellum-safewbc.md](../entities/paper-motion-cerebellum-safewbc.md) | [catalog](../../sources/papers/motion_cerebellum_survey_36_safewbc.md) |
| 37 | SafeFall | [paper-hrl-stack-41-safefall.md](../entities/paper-hrl-stack-41-safefall.md) | [catalog](../../sources/papers/motion_cerebellum_64_catalog.md) |

## 架构与路线图

```mermaid
flowchart LR
    REF["参考运动 + 物理一致性约束"]
    FIX["修正参考轨迹 (对齐动力学接触 / 速度 / 根部运动)"]
    TRK["通用全身跟踪基座 (OmniTrack / BeyondMimic / SONIC / HoloMotion-1 / HumanoidGPT / M3imic / RGMT / Any2Track)"]
    SAFE["数据筛选与约束安全机制 (LIMMT / Stubborn / ConstrainedMimic / SafeWBC / SafeFall)"]
    OUT["物理可执行的全身跟踪策略"]

    REF --> FIX
    FIX --> TRK
    FIX --> SAFE
    TRK --> OUT
    SAFE --> OUT
```

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- [运动小脑技术地图](./humanoid-motion-cerebellum-technology-map.md)
- [人形 RL 身体系统栈](./humanoid-rl-motion-control-body-system-stack.md)

## 参考来源

- [wechat_embodied_ai_lab_humanoid_motion_cerebellum_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_motion_cerebellum_survey.md)
- [motion_cerebellum_64_catalog.md](../../sources/papers/motion_cerebellum_64_catalog.md)
- [motion_cerebellum_survey_34_stubborn](../../sources/papers/motion_cerebellum_survey_34_stubborn.md)

## 推荐继续阅读

- [Loco-Manip 8 篇技术地图](./loco-manip-8-papers-technology-map.md)
