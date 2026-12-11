---
type: entity
tags: [paper, loco-manipulation, loco-manip-161-survey, humanoid]
status: complete
updated: 2026-12-10
venue: "curated"
summary: "ExBody2 把本体状态与关节序列、人类视频/动捕轨迹转成可跟踪的身体目标，并通过异构动捕与合成平衡数据、教师-学生知识迁移、IK/动作重定向训练或组合全身策略，最终输出全身轨迹/动作序列、低层控制器目标。关键点是用特权信息训练教师策略，再把能力蒸馏到只能使用部署观测的学生策略。"
original: ../../sources/papers/loco_manip_161_survey_007_exbody2.md
sources:
  - ../../sources/papers/loco_manip_161_survey_007_exbody2.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md
  - ../../sources/papers/humanoid_loco_manip_161_catalog.md
related:
  - ../overview/humanoid-loco-manip-161-papers-technology-map.md
  - ../overview/loco-manip-161-category-01-motion-base-wbt.md
  - ../tasks/loco-manipulation.md
---

# ExBody2

**ExBody2** 收录于 [具身智能研究室 · 人形 Loco-Manip 161 篇长文](https://mp.weixin.qq.com/s/pACh9EhsISiyPGdiiR0C3A) **第 007/161** 篇，归类为 **01 运控基座与通用全身跟踪**。

## 一句话定义

ExBody2 把本体状态与关节序列、人类视频/动捕轨迹转成可跟踪的身体目标，并通过异构动捕与合成平衡数据、教师-学生知识迁移、IK/动作重定向训练或组合全身策略，最终输出全身轨迹/动作序列、低层控制器目标。关键点是用特权信息训练教师策略，再把能力蒸馏到只能使用部署观测的学生策略。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Loco-Manip | Loco-Manipulation | 行走与操作动力学耦合的全身任务 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制层 |
| VLA | Vision-Language-Action | 视觉-语言-动作多模态策略 |

## 为什么重要

- ExBody2 把本体状态与关节序列、人类视频/动捕轨迹转成可跟踪的身体目标，并通过异构动捕与合成平衡数据、教师-学生知识迁移、IK/动作重定向训练或组合全身策略，最终输出全身轨迹/动作序列、低层控制器目标。关键点是用特权信息训练教师策略，再把能力蒸馏到只能使用部署观测的学生策略。
- 人形 Loco-Manip 161 篇 **#007/161** · 运控基座与通用全身跟踪。

## 核心机制（归纳）

### 策展导读要点

ExBody2 把本体状态与关节序列、人类视频/动捕轨迹转成可跟踪的身体目标，并通过异构动捕与合成平衡数据、教师-学生知识迁移、IK/动作重定向训练或组合全身策略，最终输出全身轨迹/动作序列、低层控制器目标。关键点是用特权信息训练教师策略，再把能力蒸馏到只能使用部署观测的学生策略。

### 方法流程图

```mermaid
flowchart LR
    Data["人类视频/动捕与合成平衡数据 + 本体状态"] --> Target["可跟踪身体目标与 IK 重定向"]
    Target --> Teacher["特权信息教师策略训练"]
    Teacher --> Distill["教师-学生知识迁移 (蒸馏到部署观测)"]
    Distill --> Out["全身轨迹/动作序列与低层控制器目标"]
```

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 007/161 |
| 分组 | 01 运控基座与通用全身跟踪 |
| 原文题目 | ExBody2: Advanced Expressive Humanoid Whole-Body Control |
| 机构 | UC San Diego、UC Berkeley、MIT |
| 发表日期 | 2025年3月12日 |
| 论文/项目 | https://exbody2.github.io |

## 评测与指标

- 本条目为 161 篇清单索引条目，**未搬运原文量化 benchmark 与实机指标**；评测口径与具体数值以原文 PDF / 项目页为准。
- 评测原始出处：[原文 / 项目页](https://exbody2.github.io)（见上方「核心信息」表「论文/项目」一行）。
- 横向评测对照请回到 [分类 hub](../overview/loco-manip-161-category-01-motion-base-wbt.md) 与 [技术地图](../overview/humanoid-loco-manip-161-papers-technology-map.md)。

## 结论

**ExBody2 在 161 篇中的坐标是「通用全身跟踪底座」：它把人类视频/动捕轨迹统一成可跟踪的身体目标，而方法上真正的要点是用特权信息训练教师、再蒸馏给只有部署观测的学生。**

- 起作用的机制是教师-学生知识迁移：训练期可用特权信息，部署期只靠本体状态与关节序列，异构动捕与合成平衡数据用来补齐可跟踪目标的覆盖面。
- 定位在 **01 运控基座与通用全身跟踪**，输出是全身轨迹/动作序列与低层控制器目标，供上层 loco-manip 任务复用，而不是解决某个具体操作任务。
- 适用边界：本页是清单索引条目、只提供地图坐标，量化 benchmark 与实机指标须回到原文/项目页；单篇工作也不自动解决底层 WBC 鲁棒性。

## 与其他工作对比

- 与 [humanoid-loco-manip-161-papers-technology-map](../overview/humanoid-loco-manip-161-papers-technology-map.md)、[loco-manip-161-category-01-motion-base-wbt](../overview/loco-manip-161-category-01-motion-base-wbt.md)、[loco-manipulation](../tasks/loco-manipulation.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 常见误区与局限

1. 161 篇策展条目提供 **地图坐标**；量化 benchmark 与实机指标以原文 PDF / 项目页为准。
2. Loco-manip 单篇工作不自动解决 **底层 WBC 鲁棒性**；须与运控/接触控制对照。

## 关联页面

- [动作重定向](../methods/motion-retargeting-gmr.md) — 延伸阅读，对照跨本体运动映射问题。

## 关联页面

- 技术地图：[humanoid-loco-manip-161-papers-technology-map.md](../overview/humanoid-loco-manip-161-papers-technology-map.md)
- 分类 hub：[loco-manip-161-category-01-motion-base-wbt.md](../overview/loco-manip-161-category-01-motion-base-wbt.md)
- 原始 source：[loco_manip_161_survey_007_exbody2.md](../../sources/papers/loco_manip_161_survey_007_exbody2.md)

## 参考来源

- [loco_manip_161_survey_007_exbody2.md](../../sources/papers/loco_manip_161_survey_007_exbody2.md) — 161 篇策展摘录
- [humanoid_loco_manip_161_catalog.md](../../sources/papers/humanoid_loco_manip_161_catalog.md)
- [wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md)

## 推荐继续阅读

- [Loco-Manipulation 任务页](../tasks/loco-manipulation.md)
- 同题深读/既有实体：[paper-loco-manip-161-007-exbody2](../entities/paper-loco-manip-161-007-exbody2.md)
