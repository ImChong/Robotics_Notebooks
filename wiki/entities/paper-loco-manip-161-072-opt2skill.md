---
type: entity
tags: [paper, loco-manipulation, loco-manip-161-survey, humanoid]
status: complete
updated: 2026-12-10
venue: "curated"
summary: "Opt2Skill 先从相机图像/多视角观测、仿真交互数据、接触力/触觉信号恢复场景、目标或运动表征，再用PPO/RL 策略训练、ACT/行为克隆模仿学习、IK/动作重定向生成关节位置/力矩命令、全身轨迹/动作序列。关键点是把任务拆成可路由的技能或专家策略，再用高层模块在执行中选择和组合。"
original: ../../sources/papers/loco_manip_161_survey_072_opt2skill.md
sources:
  - ../../sources/papers/loco_manip_161_survey_072_opt2skill.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md
  - ../../sources/papers/humanoid_loco_manip_161_catalog.md
related:
  - ../overview/humanoid-loco-manip-161-papers-technology-map.md
  - ../overview/loco-manip-161-category-03-visuomotor.md
  - ../tasks/loco-manipulation.md
---

# Opt2Skill

**Opt2Skill** 收录于 [具身智能研究室 · 人形 Loco-Manip 161 篇长文](https://mp.weixin.qq.com/s/pACh9EhsISiyPGdiiR0C3A) **第 072/161** 篇，归类为 **03 视觉感知驱动的人形移动操作**。

## 一句话定义

Opt2Skill 先从相机图像/多视角观测、仿真交互数据、接触力/触觉信号恢复场景、目标或运动表征，再用PPO/RL 策略训练、ACT/行为克隆模仿学习、IK/动作重定向生成关节位置/力矩命令、全身轨迹/动作序列。关键点是把任务拆成可路由的技能或专家策略，再用高层模块在执行中选择和组合。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Loco-Manip | Loco-Manipulation | 行走与操作动力学耦合的全身任务 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制层 |
| VLA | Vision-Language-Action | 视觉-语言-动作多模态策略 |

## 为什么重要

- Opt2Skill 先从相机图像/多视角观测、仿真交互数据、接触力/触觉信号恢复场景、目标或运动表征，再用PPO/RL 策略训练、ACT/行为克隆模仿学习、IK/动作重定向生成关节位置/力矩命令、全身轨迹/动作序列。关键点是把任务拆成可路由的技能或专家策略，再用高层模块在执行中选择和组合。
- 人形 Loco-Manip 161 篇 **#072/161** · 视觉感知驱动的人形移动操作。

## 核心机制（归纳）

### 策展导读要点

Opt2Skill 先从相机图像/多视角观测、仿真交互数据、接触力/触觉信号恢复场景、目标或运动表征，再用PPO/RL 策略训练、ACT/行为克隆模仿学习、IK/动作重定向生成关节位置/力矩命令、全身轨迹/动作序列。关键点是把任务拆成可路由的技能或专家策略，再用高层模块在执行中选择和组合。

### 方法流程图

```mermaid
flowchart LR
    In["多视角观测/仿真交互/接触力与触觉信号"] --> Rep["恢复场景/目标/运动表征"]
    Rep --> Opt["IK/动作重定向 (动力学可行轨迹)"]
    Opt --> Learn["ACT/行为克隆 + PPO/RL + 可路由技能组合"]
    Learn --> Out["关节位置与力矩命令/全身轨迹与动作序列"]
```

## 工程实践

### 源码运行时序图

**不适用**：官方入口 https://github.com/learning-humanoid-locomotion/learning-humanoid-locomotion.github.io 经核查仅包含项目静态主页或占位说明，未提供可独立运行的训练/推理代码入口。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 072/161 |
| 分组 | 03 视觉感知驱动的人形移动操作 |
| 原文题目 | Opt2Skill: Imitating Dynamically-feasible Whole-Body Trajectories for Versatile Humanoid Loco-Manipulation |
| 机构 | IEEE ROBOTICS AND AUTOMATION LETTERS. PREPRINT VERSION. ACCEPTED SEPTEMBER、Opt、Skill: Imitating Dynamically-feasible Whole-Body Trajectories |
| 发表日期 | 2025年10月1日 |
| 论文/项目 | https://opt2skill.github.io |

## 评测与指标

- 本条目为 161 篇清单索引条目，**未搬运原文量化 benchmark 与实机指标**；评测口径与具体数值以原文 PDF / 项目页为准。
- 评测原始出处：[原文 / 项目页](https://opt2skill.github.io)（见上方「核心信息」表「论文/项目」一行）。
- 横向评测对照请回到 [分类 hub](../overview/loco-manip-161-category-03-visuomotor.md) 与 [技术地图](../overview/humanoid-loco-manip-161-papers-technology-map.md)。

## 结论

**Opt2Skill 的关键词是 dynamically-feasible：先拿到动力学可行的全身轨迹，再让策略去模仿它，而不是让策略从零探索接触。**

- 起作用的是「可行轨迹先行」：IK/动作重定向产出关节位置/力矩命令与全身轨迹，ACT/行为克隆与 PPO/RL 在其上模仿与微调，学习负担被前移到轨迹侧。
- 输入侧显式包含 **接触力/触觉信号**，说明它面向接触丰富的 loco-manipulation，而不是只靠视觉闭环的抓放任务。
- versatile 来自组合而非单一大策略：任务被拆成可路由的技能或专家策略，由高层在执行中选择与组合。
- 本页为 161 篇 **#072/161** 清单索引条目，量化 benchmark 与实机指标以 [原文 / 项目页](https://opt2skill.github.io) 为准。

## 与其他工作对比

- 与 [humanoid-loco-manip-161-papers-technology-map](../overview/humanoid-loco-manip-161-papers-technology-map.md)、[loco-manip-161-category-03-visuomotor](../overview/loco-manip-161-category-03-visuomotor.md)、[loco-manipulation](../tasks/loco-manipulation.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 常见误区与局限

1. 161 篇策展条目提供 **地图坐标**；量化 benchmark 与实机指标以原文 PDF / 项目页为准。
2. Loco-manip 单篇工作不自动解决 **底层 WBC 鲁棒性**；须与运控/接触控制对照。

## 关联页面

- [策略优化](../methods/policy-optimization.md) — 延伸阅读，了解策略学习的优化目标。

## 关联页面

- 技术地图：[humanoid-loco-manip-161-papers-technology-map.md](../overview/humanoid-loco-manip-161-papers-technology-map.md)
- 分类 hub：[loco-manip-161-category-03-visuomotor.md](../overview/loco-manip-161-category-03-visuomotor.md)
- 原始 source：[loco_manip_161_survey_072_opt2skill.md](../../sources/papers/loco_manip_161_survey_072_opt2skill.md)

## 参考来源

- [loco_manip_161_survey_072_opt2skill.md](../../sources/papers/loco_manip_161_survey_072_opt2skill.md) — 161 篇策展摘录
- [humanoid_loco_manip_161_catalog.md](../../sources/papers/humanoid_loco_manip_161_catalog.md)
- [wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md)

## 推荐继续阅读

- [Loco-Manipulation 任务页](../tasks/loco-manipulation.md)
- 同题深读/既有实体：[paper-loco-manip-161-072-opt2skill](../entities/paper-loco-manip-161-072-opt2skill.md)
