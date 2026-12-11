---
type: overview
tags: [motion-cerebellum, humanoid, category-hub, survey, real-tasks]
status: complete
updated: 2026-12-10
summary: "运动小脑 64 篇长文 · H 真实任务（8 篇）— 任务等站位。"
original: ../../sources/papers/motion_cerebellum_survey_53_hoist.md
sources:
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_motion_cerebellum_survey.md
  - ../../sources/papers/motion_cerebellum_64_catalog.md
  - ../../sources/papers/motion_cerebellum_survey_53_hoist.md
related:
  - ./humanoid-motion-cerebellum-technology-map.md
  - ../entities/paper-doorman-opening-sim2real-door.md
  - ../entities/paper-motion-cerebellum-hoist.md
  - ../entities/paper-splitadapter-load-aware-loco-manipulation.md
  - ../entities/paper-hrl-stack-39-closing-sim-to-real-gap-for-heavy-lo.md
---

# 运动小脑分类 H：真实任务

> **分类页**：对应 [具身智能研究室 · 运动小脑 64 篇长文](https://mp.weixin.qq.com/s/Kx9myecE1Z0eGqOapoqQnA) 的 **H 真实任务** 分组；总地图见 [运动小脑技术地图](./humanoid-motion-cerebellum-technology-map.md)。

## 一句话定义

**运动小脑分类 H：真实任务**：运动小脑 64 篇长文 · H 真实任务（8 篇）— 任务等站位。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制层 |
| RL | Reinforcement Learning | 通过与环境交互学习策略的范式 |
| VLA | Vision-Language-Action | 上层策略调用身体 API 的典型形态 |

## 为什么重要

- **研究与工程定位：** 运动小脑 64 篇长文 · H 真实任务（8 篇）— 任务等站位。
- **知识网络作用：** 补充同类方法、系统边界与选型证据，支撑下游控制器或系统集成设计。

## 核心机制

运动小脑 64 篇长文 · H 真实任务（8 篇）— 任务等站位。

```mermaid
flowchart LR
    A["输入观测/条件信号"] --> B["核心建模与策略/估计模块"]
    B --> C["输出控制动作/状态估计"]
```

## 工程实践

- 在工程复现与系统集成中需明确实时预算、硬件接口/仿真环境版本与安全保护阈值，并按目标平台标定关键超参。

## 核心问题

任务：开门把视觉、接触、移动和平衡全照出来。输入是 RGB 图像和开门任务状态；实现上在仿真中训练 pixel-to-action 策略，再通过视觉随机化和真实部署适配完成开门；重点是从像素直接迁移到人形真机操作。

## 本组论文（8 篇）

| # | 工作 | Wiki 实体 | Source |
|---|------|-----------|--------|
| 52 | DoorMan | [paper-doorman-opening-sim2real-door.md](../entities/paper-doorman-opening-sim2real-door.md) | [catalog](../../sources/papers/motion_cerebellum_64_catalog.md) |
| 53 | HOIST | [paper-motion-cerebellum-hoist.md](../entities/paper-motion-cerebellum-hoist.md) | [catalog](../../sources/papers/motion_cerebellum_survey_53_hoist.md) |
| 54 | SplitAdapter | [paper-splitadapter-load-aware-loco-manipulation.md](../entities/paper-splitadapter-load-aware-loco-manipulation.md) | [catalog](../../sources/papers/motion_cerebellum_64_catalog.md) |
| 55 | HALO | [paper-hrl-stack-39-closing-sim-to-real-gap-for-heavy-lo.md](../entities/paper-hrl-stack-39-closing-sim-to-real-gap-for-heavy-lo.md) | [catalog](../../sources/papers/motion_cerebellum_64_catalog.md) |
| 56 | HumanoidMimicGen | [paper-humanoidmimicgen](../entities/paper-humanoidmimicgen.md) | [catalog](../../sources/papers/motion_cerebellum_survey_56_humanoidmimicgen.md) |
| 57 | GRAIL | [paper-grail.md](../entities/paper-grail.md) | [catalog](../../sources/papers/motion_cerebellum_survey_57_grail.md) |
| 58 | OASIS | [paper-loco-manip-04-oasis.md](../entities/paper-loco-manip-04-oasis.md) | [catalog](../../sources/papers/motion_cerebellum_64_catalog.md) |
| 59 | LadderMan | [paper-ladderman-humanoid-perceptive-ladder-climbing.md](../entities/paper-ladderman-humanoid-perceptive-ladder-climbing.md) | [catalog](../../sources/papers/motion_cerebellum_64_catalog.md) |

## 架构与路线图

```mermaid
flowchart LR
    SIM["仿真训练、视觉随机化与真实部署适配"]
    VIS["像素到真机任务闭环 (DoorMan 开门 / LadderMan 梯子攀爬)"]
    LOAD["负载与重物稳定控制 (HOIST 悬吊负载 / SplitAdapter / HALO)"]
    DATA["仿真轨迹与资产生成任务 (HumanoidMimicGen / GRAIL / OASIS)"]
    OUT["视觉、接触、移动与平衡全链路真机任务落地"]

    SIM --> VIS
    SIM --> LOAD
    SIM --> DATA
    VIS --> OUT
    LOAD --> OUT
    DATA --> OUT
```

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- [运动小脑技术地图](./humanoid-motion-cerebellum-technology-map.md)
- [人形 RL 身体系统栈](./humanoid-rl-motion-control-body-system-stack.md)

## 参考来源

- [wechat_embodied_ai_lab_humanoid_motion_cerebellum_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_motion_cerebellum_survey.md)
- [motion_cerebellum_64_catalog.md](../../sources/papers/motion_cerebellum_64_catalog.md)
- [motion_cerebellum_survey_53_hoist](../../sources/papers/motion_cerebellum_survey_53_hoist.md)

## 推荐继续阅读

- [Loco-Manip 8 篇技术地图](./loco-manip-8-papers-technology-map.md)
