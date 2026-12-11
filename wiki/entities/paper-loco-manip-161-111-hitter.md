---
type: entity
tags: [paper, loco-manipulation, loco-manip-161-survey, humanoid]
status: complete
updated: 2026-12-10
venue: "curated"
summary: "HITTER 先从人类视频/动捕轨迹、接触力/触觉信号恢复场景、目标或运动表征，再用PPO/RL 策略训练、ACT/行为克隆模仿学习、全身控制器/WBC/MPC生成全身轨迹/动作序列、低层控制器目标。关键点是把任务拆成可路由的技能或专家策略，再用高层模块在执行中选择和组合。"
original: ../../sources/papers/loco_manip_161_survey_111_hitter.md
sources:
  - ../../sources/papers/loco_manip_161_survey_111_hitter.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md
  - ../../sources/papers/humanoid_loco_manip_161_catalog.md
related:
  - ../overview/humanoid-loco-manip-161-papers-technology-map.md
  - ../overview/loco-manip-161-category-05-mocap-human-video.md
  - ../tasks/loco-manipulation.md
---

# HITTER

**HITTER** 收录于 [具身智能研究室 · 人形 Loco-Manip 161 篇长文](https://mp.weixin.qq.com/s/pACh9EhsISiyPGdiiR0C3A) **第 111/161** 篇，归类为 **05 动捕、人类视频与交互动作规划**。

## 一句话定义

HITTER 先从人类视频/动捕轨迹、接触力/触觉信号恢复场景、目标或运动表征，再用PPO/RL 策略训练、ACT/行为克隆模仿学习、全身控制器/WBC/MPC生成全身轨迹/动作序列、低层控制器目标。关键点是把任务拆成可路由的技能或专家策略，再用高层模块在执行中选择和组合。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Loco-Manip | Loco-Manipulation | 行走与操作动力学耦合的全身任务 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制层 |
| VLA | Vision-Language-Action | 视觉-语言-动作多模态策略 |

## 为什么重要

- HITTER 先从人类视频/动捕轨迹、接触力/触觉信号恢复场景、目标或运动表征，再用PPO/RL 策略训练、ACT/行为克隆模仿学习、全身控制器/WBC/MPC生成全身轨迹/动作序列、低层控制器目标。关键点是把任务拆成可路由的技能或专家策略，再用高层模块在执行中选择和组合。
- 人形 Loco-Manip 161 篇 **#111/161** · 动捕、人类视频与交互动作规划。

## 核心机制（归纳）

### 策展导读要点

HITTER 先从人类视频/动捕轨迹、接触力/触觉信号恢复场景、目标或运动表征，再用PPO/RL 策略训练、ACT/行为克隆模仿学习、全身控制器/WBC/MPC生成全身轨迹/动作序列、低层控制器目标。关键点是把任务拆成可路由的技能或专家策略，再用高层模块在执行中选择和组合。

### 方法流程图

```mermaid
flowchart LR
    In["人类视频与动捕轨迹 / 接触力与触觉信号"] --> Repr["恢复场景、目标与运动表征"]
    Repr --> Router["高层规划路由与技能组合"]
    Router --> Skills["可路由技能与专家策略 (PPO/RL 与 ACT/行为克隆)"]
    Skills --> WBC["全身控制器 WBC 与 MPC"]
    WBC --> Out["全身轨迹与动作序列 / 低层控制器目标"]
```

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 111/161 |
| 分组 | 05 动捕、人类视频与交互动作规划 |
| 原文题目 | HITTER: A HumanoId Table TEnnis Robot via Hierarchical Planning and Learning |
| 机构 | （见原文） |
| 发表日期 | 2025年9月4日 |
| 论文/项目 | https://humanoid-table-tennis.github.io |

## 评测与指标

- 本条目为 161 篇清单索引条目，**未搬运原文量化 benchmark 与实机指标**；评测口径与具体数值以原文 PDF / 项目页为准。
- 评测原始出处：[原文 / 项目页](https://humanoid-table-tennis.github.io)（见上方「核心信息」表「论文/项目」一行）。
- 横向评测对照请回到 [分类 hub](../overview/loco-manip-161-category-05-mocap-human-video.md) 与 [技术地图](../overview/humanoid-loco-manip-161-papers-technology-map.md)。

## 结论

**HITTER 对高动态接触任务给出的是分层答案：把打乒乓拆成上层规划加下层学到的技能，而不是端到端学一个大策略。**

- 起作用的机制是技能/专家策略的路由与组合，由高层模块在执行中选择；底层由 PPO/RL、行为克隆与 WBC/MPC 产出全身轨迹与低层控制器目标。
- 依赖强先验：观测侧要有人类视频/动捕轨迹与接触力/触觉信号，缺少示范来源的任务不能直接套这套流程。
- 乒乓是窄域、强时限的任务，在这上面跑通不等于具备通用 loco-manip 能力，也不代表底层 WBC 鲁棒性已解决。
- 有公开项目页可查；本页为清单索引条目，量化指标与实机口径以原文为准。

## 与其他工作对比

- 与 [humanoid-loco-manip-161-papers-technology-map](../overview/humanoid-loco-manip-161-papers-technology-map.md)、[loco-manip-161-category-05-mocap-human-video](../overview/loco-manip-161-category-05-mocap-human-video.md)、[loco-manipulation](../tasks/loco-manipulation.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 常见误区与局限

1. 161 篇策展条目提供 **地图坐标**；量化 benchmark 与实机指标以原文 PDF / 项目页为准。
2. Loco-manip 单篇工作不自动解决 **底层 WBC 鲁棒性**；须与运控/接触控制对照。

## 关联页面

- [策略优化](../methods/policy-optimization.md) — 延伸阅读，了解策略学习的优化目标。

## 关联页面

- 技术地图：[humanoid-loco-manip-161-papers-technology-map.md](../overview/humanoid-loco-manip-161-papers-technology-map.md)
- 分类 hub：[loco-manip-161-category-05-mocap-human-video.md](../overview/loco-manip-161-category-05-mocap-human-video.md)
- 原始 source：[loco_manip_161_survey_111_hitter.md](../../sources/papers/loco_manip_161_survey_111_hitter.md)

## 参考来源

- [loco_manip_161_survey_111_hitter.md](../../sources/papers/loco_manip_161_survey_111_hitter.md) — 161 篇策展摘录
- [humanoid_loco_manip_161_catalog.md](../../sources/papers/humanoid_loco_manip_161_catalog.md)
- [wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md)

## 推荐继续阅读

- [Loco-Manipulation 任务页](../tasks/loco-manipulation.md)
- 同题深读/既有实体：[paper-loco-manip-161-111-hitter](../entities/paper-loco-manip-161-111-hitter.md)
