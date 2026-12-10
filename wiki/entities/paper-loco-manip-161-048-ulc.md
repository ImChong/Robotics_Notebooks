---
type: entity
tags: [paper, loco-manipulation, loco-manip-161-survey, humanoid]
status: complete
updated: 2026-12-10
venue: "curated"
summary: "ULC 把本体状态与关节序列、接触力/触觉信号转成可跟踪的身体目标，并通过PPO/RL 策略训练、全身控制器/WBC/MPC、分层技能/专家策略训练或组合全身策略，最终输出关节位置/力矩命令、全身轨迹/动作序列、低层控制器目标。关键点是把任务拆成可路由的技能或专家策略，再用高层模块在执行中选择和组合。"
original: ../../sources/papers/loco_manip_161_survey_048_ulc.md
sources:
  - ../../sources/papers/loco_manip_161_survey_048_ulc.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md
  - ../../sources/papers/humanoid_loco_manip_161_catalog.md
related:
  - ../overview/humanoid-loco-manip-161-papers-technology-map.md
  - ../overview/loco-manip-161-category-02-upper-body-interface.md
  - ../tasks/loco-manipulation.md
---

# ULC

**ULC** 收录于 [具身智能研究室 · 人形 Loco-Manip 161 篇长文](https://mp.weixin.qq.com/s/pACh9EhsISiyPGdiiR0C3A) **第 048/161** 篇，归类为 **02 上半身中心控制与移动操作接口**。

## 一句话定义

ULC 把本体状态与关节序列、接触力/触觉信号转成可跟踪的身体目标，并通过PPO/RL 策略训练、全身控制器/WBC/MPC、分层技能/专家策略训练或组合全身策略，最终输出关节位置/力矩命令、全身轨迹/动作序列、低层控制器目标。关键点是把任务拆成可路由的技能或专家策略，再用高层模块在执行中选择和组合。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Loco-Manip | Loco-Manipulation | 行走与操作动力学耦合的全身任务 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制层 |
| VLA | Vision-Language-Action | 视觉-语言-动作多模态策略 |

## 为什么重要

- ULC 把本体状态与关节序列、接触力/触觉信号转成可跟踪的身体目标，并通过PPO/RL 策略训练、全身控制器/WBC/MPC、分层技能/专家策略训练或组合全身策略，最终输出关节位置/力矩命令、全身轨迹/动作序列、低层控制器目标。关键点是把任务拆成可路由的技能或专家策略，再用高层模块在执行中选择和组合。
- 人形 Loco-Manip 161 篇 **#048/161** · 上半身中心控制与移动操作接口。

## 核心机制（归纳）

### 策展导读要点

ULC 把本体状态与关节序列、接触力/触觉信号转成可跟踪的身体目标，并通过PPO/RL 策略训练、全身控制器/WBC/MPC、分层技能/专家策略训练或组合全身策略，最终输出关节位置/力矩命令、全身轨迹/动作序列、低层控制器目标。关键点是把任务拆成可路由的技能或专家策略，再用高层模块在执行中选择和组合。

### 方法流程图

```mermaid
flowchart LR
    Obs["本体状态与关节序列 + 接触力/触觉信号"] --> Target["可跟踪身体目标"]
    Target --> Route["高层模块选择与组合 (分层技能/专家策略)"]
    Route --> Ctrl["PPO/RL 策略训练 + WBC/MPC"]
    Ctrl --> Out["关节位置与力矩命令/全身轨迹/低层控制器目标"]
```

## 工程实践

### 源码运行时序图

**不适用**：官方入口 https://github.com/Hellod035/ULC 经核查仅包含项目静态主页或占位说明，未提供可独立运行的训练/推理代码入口。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 048/161 |
| 分组 | 02 上半身中心控制与移动操作接口 |
| 原文题目 | ULC: A Unified and Fine-Grained Controller for Humanoid Loco-Manipulation |
| 机构 | （见原文） |
| 发表日期 | 2026年3月2日 |
| 论文/项目 | https://hellod035.github.io/ULC/ |

## 评测与指标

- 本条目为 161 篇清单索引条目，**未搬运原文量化 benchmark 与实机指标**；评测口径与具体数值以原文 PDF / 项目页为准。
- 评测原始出处：[原文 / 项目页](https://hellod035.github.io/ULC/)（见上方「核心信息」表「论文/项目」一行）。
- 横向评测对照请回到 [分类 hub](../overview/loco-manip-161-category-02-upper-body-interface.md) 与 [技术地图](../overview/humanoid-loco-manip-161-papers-technology-map.md)。

## 结论

**ULC 把「统一且细粒度的全身控制器」做成可路由的技能/专家结构：高层在执行中选择与组合，低层直接输出关节位置/力矩命令，避免为每类移动操作任务各做一套控制器。**

- 起作用的机制是分层技能/专家策略加高层路由，配合 PPO/RL 训练与 WBC/MPC，把接触力/触觉信号与本体状态一起转成可跟踪的身体目标。
- 定位在 **02 上半身中心控制与移动操作接口**：它提供的是移动操作的控制接口层，不承担任务级规划。
- 适用边界：本页为清单索引条目，机构与量化指标须回到原文 / 项目页；单篇控制器工作也不自动解决底层 WBC 鲁棒性。

## 与其他工作对比

- 与 [humanoid-loco-manip-161-papers-technology-map](../overview/humanoid-loco-manip-161-papers-technology-map.md)、[loco-manip-161-category-02-upper-body-interface](../overview/loco-manip-161-category-02-upper-body-interface.md)、[loco-manipulation](../tasks/loco-manipulation.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 常见误区与局限

1. 161 篇策展条目提供 **地图坐标**；量化 benchmark 与实机指标以原文 PDF / 项目页为准。
2. Loco-manip 单篇工作不自动解决 **底层 WBC 鲁棒性**；须与运控/接触控制对照。

## 关联页面

- [策略优化](../methods/policy-optimization.md) — 延伸阅读，了解策略学习的优化目标。

## 关联页面

- 技术地图：[humanoid-loco-manip-161-papers-technology-map.md](../overview/humanoid-loco-manip-161-papers-technology-map.md)
- 分类 hub：[loco-manip-161-category-02-upper-body-interface.md](../overview/loco-manip-161-category-02-upper-body-interface.md)
- 原始 source：[loco_manip_161_survey_048_ulc.md](../../sources/papers/loco_manip_161_survey_048_ulc.md)

## 参考来源

- [loco_manip_161_survey_048_ulc.md](../../sources/papers/loco_manip_161_survey_048_ulc.md) — 161 篇策展摘录
- [humanoid_loco_manip_161_catalog.md](../../sources/papers/humanoid_loco_manip_161_catalog.md)
- [wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md)

## 推荐继续阅读

- [Loco-Manipulation 任务页](../tasks/loco-manipulation.md)
- 同题深读/既有实体：[paper-loco-manip-161-048-ulc](../entities/paper-loco-manip-161-048-ulc.md)
