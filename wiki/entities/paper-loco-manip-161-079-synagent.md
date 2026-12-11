---
type: entity
tags: [paper, loco-manipulation, loco-manip-161-survey, humanoid]
status: complete
updated: 2026-12-10
venue: "curated"
summary: "SynAgent 先从相机图像/多视角观测恢复场景、目标或运动表征，再用教师-学生知识迁移、PPO/RL 策略训练、扩散策略/流匹配生成全身轨迹/动作序列、地形/场景表征。关键点是用特权信息训练教师策略，再把能力蒸馏到只能使用部署观测的学生策略。"
original: ../../sources/papers/loco_manip_161_survey_079_synagent.md
sources:
  - ../../sources/papers/loco_manip_161_survey_079_synagent.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md
  - ../../sources/papers/humanoid_loco_manip_161_catalog.md
related:
  - ../overview/humanoid-loco-manip-161-papers-technology-map.md
  - ../overview/loco-manip-161-category-03-visuomotor.md
  - ../tasks/loco-manipulation.md
---

# SynAgent

**SynAgent** 收录于 [具身智能研究室 · 人形 Loco-Manip 161 篇长文](https://mp.weixin.qq.com/s/pACh9EhsISiyPGdiiR0C3A) **第 079/161** 篇，归类为 **03 视觉感知驱动的人形移动操作**。

## 一句话定义

SynAgent 先从相机图像/多视角观测恢复场景、目标或运动表征，再用教师-学生知识迁移、PPO/RL 策略训练、扩散策略/流匹配生成全身轨迹/动作序列、地形/场景表征。关键点是用特权信息训练教师策略，再把能力蒸馏到只能使用部署观测的学生策略。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Loco-Manip | Loco-Manipulation | 行走与操作动力学耦合的全身任务 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制层 |
| VLA | Vision-Language-Action | 视觉-语言-动作多模态策略 |

## 为什么重要

- SynAgent 先从相机图像/多视角观测恢复场景、目标或运动表征，再用教师-学生知识迁移、PPO/RL 策略训练、扩散策略/流匹配生成全身轨迹/动作序列、地形/场景表征。关键点是用特权信息训练教师策略，再把能力蒸馏到只能使用部署观测的学生策略。
- 人形 Loco-Manip 161 篇 **#079/161** · 视觉感知驱动的人形移动操作。

## 核心机制（归纳）

### 策展导读要点

SynAgent 先从相机图像/多视角观测恢复场景、目标或运动表征，再用教师-学生知识迁移、PPO/RL 策略训练、扩散策略/流匹配生成全身轨迹/动作序列、地形/场景表征。关键点是用特权信息训练教师策略，再把能力蒸馏到只能使用部署观测的学生策略。

### 方法流程图

```mermaid
flowchart LR
    Obs["多视角观测 (恢复场景/目标/运动表征)"] --> Teacher["特权信息教师策略 (PPO/RL + 扩散/流匹配 + 单体到协作迁移)"]
    Teacher --> Distill["教师-学生知识迁移 (蒸馏到部署观测)"]
    Distill --> Student["部署观测学生策略"]
    Student --> Out["全身轨迹/动作序列与地形/场景表征"]
```

## 工程实践

### 源码运行时序图

**不适用**：官方入口 https://github.com/yw0208/SynAgent 经核查仅包含项目静态主页或占位说明，未提供可独立运行的训练/推理代码入口。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 079/161 |
| 分组 | 03 视觉感知驱动的人形移动操作 |
| 原文题目 | SynAgent: Generalizable Cooperative Humanoid Manipulation via Solo-to-Cooperative Agent Synergy |
| 机构 | （见原文） |
| 发表日期 | 2026年4月20日 |
| 论文/项目 | https://yw0208.github.io/synagent/ |

## 评测与指标

- 本条目为 161 篇清单索引条目，**未搬运原文量化 benchmark 与实机指标**；评测口径与具体数值以原文 PDF / 项目页为准。
- 评测原始出处：[原文 / 项目页](https://yw0208.github.io/synagent/)（见上方「核心信息」表「论文/项目」一行）。
- 横向评测对照请回到 [分类 hub](../overview/loco-manip-161-category-03-visuomotor.md) 与 [技术地图](../overview/humanoid-loco-manip-161-papers-technology-map.md)。

## 结论

**SynAgent 处理的是协作而非单体能力：把 solo 已有的人形操作能力经 agent synergy 扩展到多体协作，再用教师-学生蒸馏把特权信息下的策略压回部署观测。**

- 真正起作用的是 **solo-to-cooperative 的迁移路径**：协作能力不从零训，这也是它宣称 generalizable 的来源。
- 部署可行性靠 **教师-学生知识迁移**：训练期用特权信息，学生只从相机图像/多视角观测恢复场景、目标与地形/场景表征。
- 本页为 161 篇清单索引条目，未搬运原文量化 benchmark；协作成功率与评测口径以 [原文 / 项目页](https://yw0208.github.io/synagent/) 为准。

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
- 原始 source：[loco_manip_161_survey_079_synagent.md](../../sources/papers/loco_manip_161_survey_079_synagent.md)

## 参考来源

- [loco_manip_161_survey_079_synagent.md](../../sources/papers/loco_manip_161_survey_079_synagent.md) — 161 篇策展摘录
- [humanoid_loco_manip_161_catalog.md](../../sources/papers/humanoid_loco_manip_161_catalog.md)
- [wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md)

## 推荐继续阅读

- [Loco-Manipulation 任务页](../tasks/loco-manipulation.md)
