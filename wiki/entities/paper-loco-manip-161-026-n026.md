---
type: entity
tags: [paper, loco-manipulation, loco-manip-161-survey, humanoid]
status: complete
updated: 2026-12-10
venue: "curated"
summary: "这篇工作把本体状态与关节序列、人类视频/动捕轨迹、仿真交互数据转成可跟踪的身体目标，并通过异构动捕与合成平衡数据、PPO/RL 策略训练、ACT/行为克隆模仿学习训练或组合全身策略，最终输出全身轨迹/动作序列、低层控制器目标。关键点是把示范轨迹压成可监督的动作预测问题，再通过动作 chunk 或闭环执行降低时序抖动。"
original: ../../sources/papers/loco_manip_161_survey_026_n026.md
sources:
  - ../../sources/papers/loco_manip_161_survey_026_n026.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md
  - ../../sources/papers/humanoid_loco_manip_161_catalog.md
related:
  - ../overview/humanoid-loco-manip-161-papers-technology-map.md
  - ../overview/loco-manip-161-category-01-motion-base-wbt.md
  - ../tasks/loco-manipulation.md
---

# 人形机器人富有表现力的全身控制

**人形机器人富有表现力的全身控制** 收录于 [具身智能研究室 · 人形 Loco-Manip 161 篇长文](https://mp.weixin.qq.com/s/pACh9EhsISiyPGdiiR0C3A) **第 026/161** 篇，归类为 **01 运控基座与通用全身跟踪**。

## 一句话定义

这篇工作把本体状态与关节序列、人类视频/动捕轨迹、仿真交互数据转成可跟踪的身体目标，并通过异构动捕与合成平衡数据、PPO/RL 策略训练、ACT/行为克隆模仿学习训练或组合全身策略，最终输出全身轨迹/动作序列、低层控制器目标。关键点是把示范轨迹压成可监督的动作预测问题，再通过动作 chunk 或闭环执行降低时序抖动。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Loco-Manip | Loco-Manipulation | 行走与操作动力学耦合的全身任务 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制层 |
| VLA | Vision-Language-Action | 视觉-语言-动作多模态策略 |

## 为什么重要

- 这篇工作把本体状态与关节序列、人类视频/动捕轨迹、仿真交互数据转成可跟踪的身体目标，并通过异构动捕与合成平衡数据、PPO/RL 策略训练、ACT/行为克隆模仿学习训练或组合全身策略，最终输出全身轨迹/动作序列、低层控制器目标。关键点是把示范轨迹压成可监督的动作预测问题，再通过动作 chunk 或闭环执行降低时序抖动。
- 人形 Loco-Manip 161 篇 **#026/161** · 运控基座与通用全身跟踪。

## 核心机制（归纳）

### 策展导读要点

这篇工作把本体状态与关节序列、人类视频/动捕轨迹、仿真交互数据转成可跟踪的身体目标，并通过异构动捕与合成平衡数据、PPO/RL 策略训练、ACT/行为克隆模仿学习训练或组合全身策略，最终输出全身轨迹/动作序列、低层控制器目标。关键点是把示范轨迹压成可监督的动作预测问题，再通过动作 chunk 或闭环执行降低时序抖动。

### 方法流程图

```mermaid
flowchart LR
    In["本体状态/人类视频与动捕/仿真交互数据"] --> Target["可跟踪身体目标 (含异构与合成平衡数据)"]
    Target --> Train["PPO/RL 与 ACT/行为克隆训练组合"]
    Train --> Chunk["动作 Chunk 与闭环执行 (降低时序抖动)"]
    Chunk --> Out["全身轨迹/动作序列与低层控制器目标"]
```

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 026/161 |
| 分组 | 01 运控基座与通用全身跟踪 |
| 原文题目 | Expressive Whole-Body Control for Humanoid Robots |
| 机构 | UC San Diego |
| 发表日期 | 2024年3月6日 |
| 论文/项目 | https://expressive-humanoid.github.io |

## 评测与指标

- 本条目为 161 篇清单索引条目，**未搬运原文量化 benchmark 与实机指标**；评测口径与具体数值以原文 PDF / 项目页为准。
- 评测原始出处：[原文 / 项目页](https://expressive-humanoid.github.io)（见上方「核心信息」表「论文/项目」一行）。
- 横向评测对照请回到 [分类 hub](../overview/loco-manip-161-category-01-motion-base-wbt.md) 与 [技术地图](../overview/humanoid-loco-manip-161-papers-technology-map.md)。

## 结论

**这条 2024 年的 UCSD 工作是「表现力全身控制」的早期基座：把示范轨迹压成可监督的动作预测问题，再用 RL 与模仿学习的组合把人类运动变成机器人可跟踪的全身策略。**

- 关键机制是「示范 → 可监督动作预测」，并用动作 chunk 或闭环执行降低时序抖动，避免逐帧回归带来的抖动累积。
- 数据侧同时依赖异构动捕与合成平衡数据、人类视频与仿真交互数据，训练侧是 PPO/RL 与 ACT/行为克隆的组合，输出落在全身轨迹与低层控制器目标上。
- 适用边界：本页是 161 篇的清单坐标（**#026**，01 运控基座与通用全身跟踪），量化 benchmark 与实机指标以原文 / 项目页为准。

## 与其他工作对比

- 与 [humanoid-loco-manip-161-papers-technology-map](../overview/humanoid-loco-manip-161-papers-technology-map.md)、[loco-manip-161-category-01-motion-base-wbt](../overview/loco-manip-161-category-01-motion-base-wbt.md)、[loco-manipulation](../tasks/loco-manipulation.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 常见误区与局限

1. 161 篇策展条目提供 **地图坐标**；量化 benchmark 与实机指标以原文 PDF / 项目页为准。
2. Loco-manip 单篇工作不自动解决 **底层 WBC 鲁棒性**；须与运控/接触控制对照。

## 关联页面

- [策略优化](../methods/policy-optimization.md) — 延伸阅读，了解策略学习的优化目标。

## 关联页面

- 技术地图：[humanoid-loco-manip-161-papers-technology-map.md](../overview/humanoid-loco-manip-161-papers-technology-map.md)
- 分类 hub：[loco-manip-161-category-01-motion-base-wbt.md](../overview/loco-manip-161-category-01-motion-base-wbt.md)
- 原始 source：[loco_manip_161_survey_026_n026.md](../../sources/papers/loco_manip_161_survey_026_n026.md)

## 参考来源

- [loco_manip_161_survey_026_n026.md](../../sources/papers/loco_manip_161_survey_026_n026.md) — 161 篇策展摘录
- [humanoid_loco_manip_161_catalog.md](../../sources/papers/humanoid_loco_manip_161_catalog.md)
- [wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md)

## 推荐继续阅读

- [Loco-Manipulation 任务页](../tasks/loco-manipulation.md)
