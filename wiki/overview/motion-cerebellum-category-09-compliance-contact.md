---
type: overview
tags: [motion-cerebellum, humanoid, category-hub, survey, compliance-contact]
status: complete
updated: 2026-12-10
summary: "运动小脑 64 篇长文 · I 柔顺与接触（5 篇）— 接触等站位。"
original: ../../sources/blogs/wechat_embodied_ai_lab_humanoid_motion_cerebellum_survey.md
sources:
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_motion_cerebellum_survey.md
  - ../../sources/papers/motion_cerebellum_64_catalog.md
related:
  - ./humanoid-motion-cerebellum-technology-map.md
  - ../entities/paper-notebook-softmimic-learning-compliant-whole-body-control.md
  - ../entities/paper-hrl-stack-36-chip.md
  - ../entities/paper-gentlehumanoid.md
  - ../entities/paper-hrl-stack-42-thor.md
---

# 运动小脑分类 I：柔顺与接触

> **分类页**：对应 [具身智能研究室 · 运动小脑 64 篇长文](https://mp.weixin.qq.com/s/Kx9myecE1Z0eGqOapoqQnA) 的 **I 柔顺与接触** 分组；总地图见 [运动小脑技术地图](./humanoid-motion-cerebellum-technology-map.md)。

## 一句话定义

**运动小脑分类 I：柔顺与接触**：运动小脑 64 篇长文 · I 柔顺与接触（5 篇）— 接触等站位。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制层 |
| RL | Reinforcement Learning | 通过与环境交互学习策略的范式 |
| VLA | Vision-Language-Action | 上层策略调用身体 API 的典型形态 |

## 为什么重要

- **研究与工程定位：** 运动小脑 64 篇长文 · I 柔顺与接触（5 篇）— 接触等站位。
- **知识网络作用：** 补充同类方法、系统边界与选型证据，支撑下游控制器或系统集成设计。

## 核心机制

运动小脑 64 篇长文 · I 柔顺与接触（5 篇）— 接触等站位。

```mermaid
flowchart LR
    A["输入观测/条件信号"] --> B["核心建模与策略/估计模块"]
    B --> C["输出控制动作/状态估计"]
```

## 工程实践

- 在工程复现与系统集成中需明确实时预算、硬件接口/仿真环境版本与安全保护阈值，并按目标平台标定关键超参。

## 核心问题

接触：柔顺全身控制也在成为 tracking 条件。输入是示例动作、本体状态和期望柔顺程度；实现上先用离线优化/扰动生成带外力、刚度条件的柔顺参考，再训练带刚度条件的全身策略去跟踪参考动作；部署时通过调节刚度命令，让同一个 G1 策略在接触场景里表现出更软或更硬的身体响应。

## 本组论文（5 篇）

| # | 工作 | Wiki 实体 | Source |
|---|------|-----------|--------|
| 60 | SoftMimic | [paper-notebook-softmimic-learning-compliant-whole-body-control.md](../entities/paper-notebook-softmimic-learning-compliant-whole-body-control.md) | [catalog](../../sources/papers/motion_cerebellum_64_catalog.md) |
| 61 | CHIP | [paper-hrl-stack-36-chip.md](../entities/paper-hrl-stack-36-chip.md) | [catalog](../../sources/papers/motion_cerebellum_64_catalog.md) |
| 62 | GentleHumanoid | [gentlehumanoid-motion-tracking.md](../entities/paper-gentlehumanoid.md) | [catalog](../../sources/papers/motion_cerebellum_64_catalog.md) |
| 63 | Thor | [paper-hrl-stack-42-thor.md](../entities/paper-hrl-stack-42-thor.md) | [catalog](../../sources/papers/motion_cerebellum_64_catalog.md) |
| 64 | WT-UMI | [paper-loco-manip-07-wt-umi.md](../entities/paper-loco-manip-07-wt-umi.md) | [catalog](../../sources/papers/motion_cerebellum_64_catalog.md) |

## 架构与路线图

```mermaid
flowchart LR
    IN["输入 (示例动作 + 本体状态 + 期望柔顺程度)"]
    REF["离线优化或扰动生成带外力与刚度条件的柔顺参考"]
    POL["训练带刚度条件的全身跟踪策略"]
    DEP["部署调节刚度命令 (软/硬身体响应切换)"]
    WORK["代表工作 (SoftMimic / CHIP / GentleHumanoid / Thor / WT-UMI)"]

    IN --> REF
    REF --> POL
    POL --> DEP
    DEP --> WORK
```

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- [运动小脑技术地图](./humanoid-motion-cerebellum-technology-map.md)
- [人形 RL 身体系统栈](./humanoid-rl-motion-control-body-system-stack.md)

## 参考来源

- [wechat_embodied_ai_lab_humanoid_motion_cerebellum_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_motion_cerebellum_survey.md)
- [motion_cerebellum_64_catalog.md](../../sources/papers/motion_cerebellum_64_catalog.md)

## 推荐继续阅读

- [Loco-Manip 8 篇技术地图](./loco-manip-8-papers-technology-map.md)
