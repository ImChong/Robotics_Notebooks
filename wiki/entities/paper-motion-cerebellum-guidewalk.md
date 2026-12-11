---
type: entity
tags: [paper, motion-cerebellum-survey, humanoid, motion-control, hit, leju]
status: complete
updated: 2026-12-10
venue: "curated"
summary: "底座：把导航接口接到地形自适应步态。输入是导航速度/路径参考、地形几何和机器人状态；实现上把参考轨迹投到可落脚地形上，再训练低层策略跟踪 SE(2) 速度接口；这样标准导航栈可以调用人形步态。"
original: ../../sources/blogs/wechat_embodied_ai_lab_humanoid_motion_cerebellum_survey.md
sources:
  - ../../sources/papers/motion_cerebellum_survey_01_guidewalk.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_motion_cerebellum_survey.md
  - ../../sources/papers/motion_cerebellum_64_catalog.md
related:
  - ../overview/humanoid-motion-cerebellum-technology-map.md
  - ../overview/motion-cerebellum-category-01-locomotion-base.md
---

# GuideWalk

**GuideWalk** 收录于 [具身智能研究室 · 运动小脑 64 篇长文](https://mp.weixin.qq.com/s/Kx9myecE1Z0eGqOapoqQnA) **第 01/64** 篇，归类为 **A 走路底座**。

## 一句话定义

底座：把导航接口接到地形自适应步态。输入是导航速度/路径参考、地形几何和机器人状态；实现上把参考轨迹投到可落脚地形上，再训练低层策略跟踪 SE(2) 速度接口；这样标准导航栈可以调用人形步态。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制层 |
| RL | Reinforcement Learning | 通过与环境交互学习策略的范式 |
| Loco-Manip | Loco-Manipulation | 行走与操作动力学耦合的全身任务 |

## 为什么重要

- 底座：把导航接口接到地形自适应步态。输入是导航速度/路径参考、地形几何和机器人状态；实现上把参考轨迹投到可落脚地形上，再训练低层策略跟踪 SE(2) 速度接口；这样标准导航栈可以调用人形步态。
- 运动小脑 64 篇 **#01/64** · 底座：把导航接口接到地形自适应步态。

## 核心机制（归纳）

### 1）策展导读要点

底座：把导航接口接到地形自适应步态。输入是导航速度/路径参考、地形几何和机器人状态；实现上把参考轨迹投到可落脚地形上，再训练低层策略跟踪 SE(2) 速度接口；这样标准导航栈可以调用人形步态。

### 2）策展导读要点

机构：哈尔滨工业大学、乐聚机器人

### 方法流程图

```mermaid
flowchart LR
    A["导航速度与路径参考"] --> C["参考轨迹投影至可落脚地形"]
    B["地形几何与机器人状态"] --> C
    C --> D["低层策略跟踪 SE(2) 速度接口"]
    D --> E["地形自适应人形步态"]
```

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 01/64 |
| 分组 | A 走路底座 |
| 机构 | 哈尔滨工业大学、乐聚机器人 |
| 论文/项目 | https://GuideWalk.github.io |

## 结论

**GuideWalk 解决的是接口问题而不是步态问题：把人形步态包装成标准导航栈可以直接调用的 SE(2) 速度接口，让导航与地形自适应各归其位。**

- 真正起作用的是两步：先把导航参考轨迹投影到可落脚地形上，再训练低层策略跟踪 SE(2) 速度指令。
- 适用边界在身体层——它让既有导航栈能驱动人形走路，但不替代 VLA/世界模型的任务规划。
- 证据强度：本页是在公众号/survey 策展编译基础上的机制归纳，量化 benchmark、消融与实机指标以原文 PDF / 项目页 <https://GuideWalk.github.io> 为准。

## 实验与评测

- 本页在公众号/survey **策展编译**基础上补充机制归纳；**量化 benchmark、消融与实机指标以原文 PDF / 项目页为准**（链接见 [参考来源](#参考来源)）。
- 与同栈姊妹篇对照时，请回到对应 **技术地图 / 42 篇栈 / BFM 地图 / VLN 地图** 总览中的实验段落。

## 与其他工作对比

- 与 [humanoid-motion-cerebellum-technology-map](../overview/humanoid-motion-cerebellum-technology-map.md)、[motion-cerebellum-category-01-locomotion-base](../overview/motion-cerebellum-category-01-locomotion-base.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 常见误区与局限

1. 运动小脑条目解决 **身体层** 问题，不替代 VLA/世界模型的任务规划。

## 关联页面

- [腿足运动控制](../tasks/locomotion.md) — 延伸阅读，对照腿足移动任务。
- [人形运动控制](../tasks/humanoid-locomotion.md) — 延伸阅读，对照人形行走与全身运动任务。

## 关联页面

- 技术地图：[humanoid-motion-cerebellum-technology-map.md](../overview/humanoid-motion-cerebellum-technology-map.md)
- 分类 hub：[motion-cerebellum-category-01-locomotion-base.md](../overview/motion-cerebellum-category-01-locomotion-base.md)

## 参考来源

- [motion_cerebellum_survey_01_guidewalk.md](../../sources/papers/motion_cerebellum_survey_01_guidewalk.md)
- [motion_cerebellum_64_catalog.md](../../sources/papers/motion_cerebellum_64_catalog.md)
- [wechat_embodied_ai_lab_humanoid_motion_cerebellum_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_motion_cerebellum_survey.md)

## 推荐继续阅读

- [机器人论文阅读笔记：GuideWalk](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/08_Navigation/GuideWalk__Learning_Unified_Autonomous_Navigation_and_Locomotion_for_Humanoid/GuideWalk__Learning_Unified_Autonomous_Navigation_and_Locomotion_for_Humanoid.html)
- [运动小脑技术地图](../overview/humanoid-motion-cerebellum-technology-map.md)
- [人形 RL 身体系统栈](../overview/humanoid-rl-motion-control-body-system-stack.md)
