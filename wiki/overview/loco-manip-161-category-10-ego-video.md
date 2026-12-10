---
type: overview
tags: [loco-manipulation, humanoid, category-hub, survey]
status: complete
updated: 2026-12-10
summary: "人形 Loco-Manip 161 篇 · 10 从人类第一视角视频学习（1 篇）— 人类 egocentric 视频学习操作经验和行为先验。"
original: ../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md
sources:
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md
  - ../../sources/papers/humanoid_loco_manip_161_catalog.md
related:
  - ./humanoid-loco-manip-161-papers-technology-map.md
---

# Loco-Manip 161 分类 10：从人类第一视角视频学习

> **分类页**：**10 从人类第一视角视频学习**；总地图见 [人形 Loco-Manip 161 篇技术地图](./humanoid-loco-manip-161-papers-technology-map.md)。

## 一句话定义

**Loco-Manip 161 分类 10：从人类第一视角视频学习**：人形 Loco-Manip 161 篇 · 10 从人类第一视角视频学习（1 篇）— 人类 egocentric 视频学习操作经验和行为先验。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Loco-Manip | Loco-Manipulation | 行走与操作动力学耦合的全身任务 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制层 |
| VLA | Vision-Language-Action | 视觉-语言-动作多模态策略 |
| WM | World Model | 学习环境动态以供想象/规划的世界模型 |
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略 |

## 为什么重要

- **研究与工程定位：** 人形 Loco-Manip 161 篇 · 10 从人类第一视角视频学习（1 篇）— 人类 egocentric 视频学习操作经验和行为先验。
- **知识网络作用：** 补充同类方法、系统边界与选型证据，支撑下游控制器或系统集成设计。

## 核心机制

人形 Loco-Manip 161 篇 · 10 从人类第一视角视频学习（1 篇）— 人类 egocentric 视频学习操作经验和行为先验。

```mermaid
flowchart LR
    A["输入观测/条件信号"] --> B["核心建模与策略/估计模块"]
    B --> C["输出控制动作/状态估计"]
```

## 工程实践

- 在工程复现与系统集成中需明确实时预算、硬件接口/仿真环境版本与安全保护阈值，并按目标平台标定关键超参。

## 核心问题

人类 egocentric 视频学习操作经验和行为先验

## 本组论文（1 篇）

| # | 工作 | Wiki 实体 |
|---|------|-----------|
| 161 | EgoVLA | [paper-loco-manip-161-161-egovla](../entities/paper-loco-manip-161-161-egovla.md) |

## 架构与路线图

```mermaid
flowchart LR
    EGO["人类第一视角视频 (Egocentric Video)"]
    PRIOR["操作经验与行为先验提取"]
    POLICY["EgoVLA (第一视角 VLA 策略)"]
    EXEC["人形 Loco-Manip 任务执行"]

    EGO --> PRIOR
    PRIOR --> POLICY
    POLICY --> EXEC
```

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- [人形 Loco-Manip 161 篇技术地图](./humanoid-loco-manip-161-papers-technology-map.md)
- [Loco-Manipulation 任务页](../tasks/loco-manipulation.md)

## 参考来源

- [wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md)
- [humanoid_loco_manip_161_catalog.md](../../sources/papers/humanoid_loco_manip_161_catalog.md)

## 推荐继续阅读

- [运动小脑 64 篇技术地图](./humanoid-motion-cerebellum-technology-map.md)
