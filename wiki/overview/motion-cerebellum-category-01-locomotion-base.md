---
type: overview
tags: [motion-cerebellum, humanoid, category-hub, survey, locomotion-base]
status: complete
updated: 2026-09-15
summary: "运动小脑 64 篇长文 · A 走路底座（10 篇）— 底座等站位。"
related:
  - ./humanoid-motion-cerebellum-technology-map.md
  - ../entities/paper-motion-cerebellum-guidewalk.md
  - ../entities/paper-motion-cerebellum-t-gmp.md
  - ../entities/paper-perceptive-bfm.md
  - ../entities/paper-motion-cerebellum-march.md
sources:
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_motion_cerebellum_survey.md
  - ../../sources/papers/motion_cerebellum_64_catalog.md
original: ../../sources/blogs/wechat_embodied_ai_lab_humanoid_motion_cerebellum_survey.md
---

# 运动小脑分类 A：走路底座

## 一句话定义

对应「运动小脑 64 篇长文」的走路底座（A 组 10 篇），梳理从导航速度/路径参考到地形自适应人形步态底座的技术谱系。

> **分类页**：对应 [具身智能研究室 · 运动小脑 64 篇长文](https://mp.weixin.qq.com/s/Kx9myecE1Z0eGqOapoqQnA) 的 **A 走路底座** 分组；总地图见 [运动小脑技术地图](./humanoid-motion-cerebellum-technology-map.md)。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制层 |
| RL | Reinforcement Learning | 通过与环境交互学习策略的范式 |
| VLA | Vision-Language-Action | 上层策略调用身体 API 的典型形态 |

## 为什么重要与核心原理

### 核心问题

底座：把导航接口接到地形自适应步态。输入是导航速度/路径参考、地形几何和机器人状态；实现上把参考轨迹投到可落脚地形上，再训练低层策略跟踪 SE(2) 速度接口；这样标准导航栈可以调用人形步态。

## 本组论文（10 篇）

| # | 工作 | Wiki 实体 | Source |
|---|------|-----------|--------|
| 01 | GuideWalk | [paper-motion-cerebellum-guidewalk.md](../entities/paper-motion-cerebellum-guidewalk.md) | [catalog](../../sources/papers/motion_cerebellum_survey_01_guidewalk.md) |
| 02 | T-GMP | [paper-motion-cerebellum-t-gmp.md](../entities/paper-motion-cerebellum-t-gmp.md) | [catalog](../../sources/papers/motion_cerebellum_survey_02_t_gmp.md) |
| 03 | PerceptiveBFM | [paper-perceptive-bfm.md](../entities/paper-perceptive-bfm.md) | [catalog](../../sources/papers/motion_cerebellum_64_catalog.md) |
| 04 | MARCH | [paper-motion-cerebellum-march.md](../entities/paper-motion-cerebellum-march.md) | [catalog](../../sources/papers/motion_cerebellum_survey_04_march.md) |
| 05 | AMS | [ams.md](../methods/ams.md) | [catalog](../../sources/papers/motion_cerebellum_64_catalog.md) |
| 06 | OmniXtreme | [paper-hrl-stack-16-omnixtreme.md](../entities/paper-hrl-stack-16-omnixtreme.md) | [catalog](../../sources/papers/motion_cerebellum_64_catalog.md) |
| 07 | PHP | [paper-hrl-stack-22-perceptive-humanoid-parkour.md](../entities/paper-hrl-stack-22-perceptive-humanoid-parkour.md) | [catalog](../../sources/papers/motion_cerebellum_64_catalog.md) |
| 08 | Deep Whole-body Parkour | [paper-deep-whole-body-parkour.md](../entities/paper-deep-whole-body-parkour.md) | [catalog](../../sources/papers/motion_cerebellum_64_catalog.md) |
| 09 | TAGA | [paper-motion-cerebellum-taga.md](../entities/paper-motion-cerebellum-taga.md) | [catalog](../../sources/papers/motion_cerebellum_survey_09_taga.md) |
| 10 | SSR | [paper-ssr-humanoid-open-world-traversal.md](../entities/paper-ssr-humanoid-open-world-traversal.md) | [catalog](../../sources/papers/motion_cerebellum_64_catalog.md) |

## 工程实践与局限

- 底座策略多将参考轨迹投到可落脚地形后以 SE(2) 速度接口训练，但高动态跑酷/越障仍受地形感知延迟、足底冲击与跨本体动力学差异约束。

## 架构与路线图

```mermaid
flowchart LR
    IN["输入 (导航速度或路径参考 / 地形几何 / 机器人状态)"]
    PROJ["参考轨迹投影至可落脚地形"]
    RL["低层 RL 步态策略训练 (跟踪 SE(2) 速度接口)"]
    WORK["代表工作 (GuideWalk / T-GMP / PerceptiveBFM / MARCH / AMS / OmniXtreme / PHP / Deep Whole-body Parkour / TAGA / SSR)"]
    OUT["标准导航栈可调用的人形地形自适应步态底座"]

    IN --> PROJ
    PROJ --> RL
    RL --> WORK
    WORK --> OUT
```

## 关联页面

- [运动小脑技术地图](./humanoid-motion-cerebellum-technology-map.md)
- [LejuBFM 通用小脑运控基座](../entities/lejubfm-bfm.md) — 乐聚公开的 Roban 2.2 动作跟踪部署基座
- [人形 RL 身体系统栈](./humanoid-rl-motion-control-body-system-stack.md)

## 参考来源

- [wechat_embodied_ai_lab_humanoid_motion_cerebellum_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_motion_cerebellum_survey.md)
- [motion_cerebellum_64_catalog.md](../../sources/papers/motion_cerebellum_64_catalog.md)

## 推荐继续阅读

- [Loco-Manip 8 篇技术地图](./loco-manip-8-papers-technology-map.md)
