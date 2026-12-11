---
type: entity
tags: [paper, motion-cerebellum-survey, humanoid, motion-control, nvidia, stanford]
status: complete
updated: 2026-12-10
venue: "curated"
summary: "安全：给 motion tracking 加实时约束层。输入是 motion tracking 策略输出和实时安全约束；实现上在策略动作外叠加约束投影/安全过滤，让跟踪参考时不突破关节、接触或碰撞边界；目标是保留动作表现同时守住安全。"
original: ../../sources/papers/motion_cerebellum_survey_35_constrainedmimic.md
sources:
  - ../../sources/papers/motion_cerebellum_survey_35_constrainedmimic.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_motion_cerebellum_survey.md
  - ../../sources/papers/motion_cerebellum_64_catalog.md
related:
  - ../overview/humanoid-motion-cerebellum-technology-map.md
  - ../overview/motion-cerebellum-category-04-wbt-base.md
---

# ConstrainedMimic

**ConstrainedMimic** 收录于 [具身智能研究室 · 运动小脑 64 篇长文](https://mp.weixin.qq.com/s/Kx9myecE1Z0eGqOapoqQnA) **第 35/64** 篇，归类为 **D 全身跟踪基座**。

## 一句话定义

安全：给 motion tracking 加实时约束层。输入是 motion tracking 策略输出和实时安全约束；实现上在策略动作外叠加约束投影/安全过滤，让跟踪参考时不突破关节、接触或碰撞边界；目标是保留动作表现同时守住安全。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制层 |
| RL | Reinforcement Learning | 通过与环境交互学习策略的范式 |
| Loco-Manip | Loco-Manipulation | 行走与操作动力学耦合的全身任务 |

## 为什么重要

- 安全：给 motion tracking 加实时约束层。输入是 motion tracking 策略输出和实时安全约束；实现上在策略动作外叠加约束投影/安全过滤，让跟踪参考时不突破关节、接触或碰撞边界；目标是保留动作表现同时守住安全。
- 运动小脑 64 篇 **#35/64** · 安全：给 motion tracking 加实时约束层。

## 核心机制（归纳）

### 1）策展导读要点

安全：给 motion tracking 加实时约束层。输入是 motion tracking 策略输出和实时安全约束；实现上在策略动作外叠加约束投影/安全过滤，让跟踪参考时不突破关节、接触或碰撞边界；目标是保留动作表现同时守住安全。

### 2）策展导读要点

机构：斯坦福大学、英伟达研究院

### 方法流程图

```mermaid
flowchart LR
    Track["Motion Tracking 策略输出"] --> Filter["实时约束投影与安全过滤层 (关节 / 接触 / 碰撞边界)"]
    Cstr["实时安全约束"] --> Filter
    Filter --> Out["兼顾动作表现与安全约束的全身执行动作"]
```

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 35/64 |
| 分组 | D 全身跟踪基座 |
| 机构 | 斯坦福大学、英伟达研究院 |
| 论文/项目 | https://danielpmorton.github.io/ |

## 结论

**ConstrainedMimic 走的是「不动策略、加一层过滤」的路线：motion tracking 该怎么跟还怎么跟，安全交给动作之外的实时约束层兜底。**

- 关键机制是在策略输出上叠加约束投影/安全过滤，让跟踪参考时不突破关节、接触或碰撞边界，目标是动作表现与安全同时保住。
- 定位在 **D 全身跟踪基座**，属身体层工作，不替代 VLA/世界模型的任务规划。
- 本页在策展编译基础上做机制归纳，量化 benchmark、消融与实机指标以 [原文 / 项目页](https://danielpmorton.github.io/) 为准。

## 实验与评测

- 本页在公众号/survey **策展编译**基础上补充机制归纳；**量化 benchmark、消融与实机指标以原文 PDF / 项目页为准**（链接见 [参考来源](#参考来源)）。
- 与同栈姊妹篇对照时，请回到对应 **技术地图 / 42 篇栈 / BFM 地图 / VLN 地图** 总览中的实验段落。

## 与其他工作对比

- 与 [humanoid-motion-cerebellum-technology-map](../overview/humanoid-motion-cerebellum-technology-map.md)、[motion-cerebellum-category-04-wbt-base](../overview/motion-cerebellum-category-04-wbt-base.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 常见误区与局限

1. 运动小脑条目解决 **身体层** 问题，不替代 VLA/世界模型的任务规划。

## 关联页面

- 技术地图：[humanoid-motion-cerebellum-technology-map.md](../overview/humanoid-motion-cerebellum-technology-map.md)
- 分类 hub：[motion-cerebellum-category-04-wbt-base.md](../overview/motion-cerebellum-category-04-wbt-base.md)
- [Whole-Body Motion Tracking · 人形全身动作跟踪](../methods/whole-body-motion-tracking.md)：ConstrainedMimic 直接面向人形全身运动跟踪基座，在策略动作输出外层叠加实时约束过滤以兼顾动作表现。
- [Safe RL（安全强化学习）](../methods/safe-rl.md)：该工作通过在策略输出端施加实时约束投影与安全过滤层，满足关节、接触与碰撞边界等安全强化学习约束。

## 参考来源

- [motion_cerebellum_survey_35_constrainedmimic.md](../../sources/papers/motion_cerebellum_survey_35_constrainedmimic.md)
- [motion_cerebellum_64_catalog.md](../../sources/papers/motion_cerebellum_64_catalog.md)
- [wechat_embodied_ai_lab_humanoid_motion_cerebellum_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_motion_cerebellum_survey.md)

## 推荐继续阅读

- [运动小脑技术地图](../overview/humanoid-motion-cerebellum-technology-map.md)
- [人形 RL 身体系统栈](../overview/humanoid-rl-motion-control-body-system-stack.md)
