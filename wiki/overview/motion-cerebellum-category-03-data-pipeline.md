---
type: overview
tags: [motion-cerebellum, humanoid, category-hub, survey, data-pipeline]
status: complete
updated: 2026-12-10
summary: "运动小脑 64 篇长文 · C 数据入口（9 篇）— 数据入口等站位。"
original: ../../sources/papers/motion_cerebellum_survey_17_tram.md
sources:
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_motion_cerebellum_survey.md
  - ../../sources/papers/motion_cerebellum_64_catalog.md
  - ../../sources/papers/motion_cerebellum_survey_17_tram.md
related:
  - ./humanoid-motion-cerebellum-technology-map.md
  - ../entities/gvhmr.md
  - ../entities/paper-tram-global-human-motion.md
  - ../entities/paper-hrl-stack-01-retargeting-matters.md
  - ../entities/paper-hrl-stack-02-make-tracking-easy.md
---

# 运动小脑分类 C：数据入口

> **分类页**：对应 [具身智能研究室 · 运动小脑 64 篇长文](https://mp.weixin.qq.com/s/Kx9myecE1Z0eGqOapoqQnA) 的 **C 数据入口** 分组；总地图见 [运动小脑技术地图](./humanoid-motion-cerebellum-technology-map.md)。

## 一句话定义

**运动小脑分类 C：数据入口**：运动小脑 64 篇长文 · C 数据入口（9 篇）— 数据入口等站位。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制层 |
| RL | Reinforcement Learning | 通过与环境交互学习策略的范式 |
| VLA | Vision-Language-Action | 上层策略调用身体 API 的典型形态 |

## 为什么重要

- **研究与工程定位：** 运动小脑 64 篇长文 · C 数据入口（9 篇）— 数据入口等站位。
- **知识网络作用：** 补充同类方法、系统边界与选型证据，支撑下游控制器或系统集成设计。

## 核心机制

运动小脑 64 篇长文 · C 数据入口（9 篇）— 数据入口等站位。

```mermaid
flowchart LR
    A["输入观测/条件信号"] --> B["核心建模与策略/估计模块"]
    B --> C["输出控制动作/状态估计"]
```

## 工程实践

- 在工程复现与系统集成中需明确实时预算、硬件接口/仿真环境版本与安全保护阈值，并按目标平台标定关键超参。

## 核心问题

数据入口：视频动作恢复到重力对齐世界坐标。输入是视频中的人体运动；实现上在重力对齐坐标系里恢复全局人体轨迹和姿态，减少相机视角带来的漂移；它给机器人重定向提供更稳定的世界系人体动作。

## 本组论文（9 篇）

| # | 工作 | Wiki 实体 | Source |
|---|------|-----------|--------|
| 16 | GVHMR | [gvhmr.md](../entities/gvhmr.md) | [catalog](../../sources/papers/motion_cerebellum_64_catalog.md) |
| 17 | TRAM | [paper-motion-cerebellum-tram.md](../entities/paper-tram-global-human-motion.md) | [catalog](../../sources/papers/motion_cerebellum_survey_17_tram.md) |
| 18 | GMR | [paper-hrl-stack-01-retargeting-matters.md](../entities/paper-hrl-stack-01-retargeting-matters.md) | [catalog](../../sources/papers/motion_cerebellum_64_catalog.md) |
| 19 | NMR | [paper-hrl-stack-02-make-tracking-easy.md](../entities/paper-hrl-stack-02-make-tracking-easy.md) | [catalog](../../sources/papers/motion_cerebellum_64_catalog.md) |
| 20 | OmniRetarget | [paper-hrl-stack-03-omniretarget.md](../entities/paper-hrl-stack-03-omniretarget.md) | [catalog](../../sources/papers/motion_cerebellum_64_catalog.md) |
| 21 | HumanX | [paper-hrl-stack-05-humanx.md](../entities/paper-hrl-stack-05-humanx.md) | [catalog](../../sources/papers/motion_cerebellum_64_catalog.md) |
| 22 | HDMI | [paper-hrl-stack-06-hdmi.md](../entities/paper-hrl-stack-06-hdmi.md) | [catalog](../../sources/papers/motion_cerebellum_64_catalog.md) |
| 23 | SUGAR | [paper-notebook-sugar-a-scalable-human-video-driven-generalizabl.md](../entities/paper-loco-manip-161-076-sugar.md) | [catalog](../../sources/papers/motion_cerebellum_64_catalog.md) |
| 24 | GenMimic | [paper-hrl-stack-04-from-generated-human-videos-to-physi.md](../entities/paper-hrl-stack-04-from-generated-human-videos-to-physi.md) | [catalog](../../sources/papers/motion_cerebellum_64_catalog.md) |

## 架构与路线图

```mermaid
flowchart LR
    VID["输入 (视频中的人体运动)"]
    GRAV["重力对齐世界系轨迹恢复 (GVHMR / TRAM: 减少相机视角漂移)"]
    RET["运动重定向与交互先验转换 (GMR / NMR / OmniRetarget / HumanX / HDMI / SUGAR / GenMimic)"]
    OUT["世界系人体动作与机器人可执行训练轨迹"]

    VID --> GRAV
    GRAV --> RET
    RET --> OUT
```

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- [运动小脑技术地图](./humanoid-motion-cerebellum-technology-map.md)
- [人形 RL 身体系统栈](./humanoid-rl-motion-control-body-system-stack.md)

## 参考来源

- [wechat_embodied_ai_lab_humanoid_motion_cerebellum_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_motion_cerebellum_survey.md)
- [motion_cerebellum_64_catalog.md](../../sources/papers/motion_cerebellum_64_catalog.md)
- [motion_cerebellum_survey_17_tram](../../sources/papers/motion_cerebellum_survey_17_tram.md)

## 推荐继续阅读

- [Loco-Manip 8 篇技术地图](./loco-manip-8-papers-technology-map.md)
