---
type: entity
tags: [paper, loco-manipulation, loco-manip-161-survey, humanoid]
status: complete
updated: 2026-12-10
venue: "curated"
summary: "HYPERmotion 先从语言指令、相机图像/多视角观测、本体状态与关节序列恢复场景、目标或运动表征，再用PPO/RL 策略训练、VLM 语义规划/路由、全身控制器/WBC/MPC生成可执行动作命令。关键点是把任务拆成可路由的技能或专家策略，再用高层模块在执行中选择和组合。"
original: ../../sources/papers/loco_manip_161_survey_065_hypermotion.md
sources:
  - ../../sources/papers/loco_manip_161_survey_065_hypermotion.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md
  - ../../sources/papers/humanoid_loco_manip_161_catalog.md
related:
  - ../overview/humanoid-loco-manip-161-papers-technology-map.md
  - ../overview/loco-manip-161-category-03-visuomotor.md
  - ../tasks/loco-manipulation.md
---

# HYPERmotion

**HYPERmotion** 收录于 [具身智能研究室 · 人形 Loco-Manip 161 篇长文](https://mp.weixin.qq.com/s/pACh9EhsISiyPGdiiR0C3A) **第 065/161** 篇，归类为 **03 视觉感知驱动的人形移动操作**。

## 一句话定义

HYPERmotion 先从语言指令、相机图像/多视角观测、本体状态与关节序列恢复场景、目标或运动表征，再用PPO/RL 策略训练、VLM 语义规划/路由、全身控制器/WBC/MPC生成可执行动作命令。关键点是把任务拆成可路由的技能或专家策略，再用高层模块在执行中选择和组合。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Loco-Manip | Loco-Manipulation | 行走与操作动力学耦合的全身任务 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制层 |
| VLA | Vision-Language-Action | 视觉-语言-动作多模态策略 |

## 为什么重要

- HYPERmotion 先从语言指令、相机图像/多视角观测、本体状态与关节序列恢复场景、目标或运动表征，再用PPO/RL 策略训练、VLM 语义规划/路由、全身控制器/WBC/MPC生成可执行动作命令。关键点是把任务拆成可路由的技能或专家策略，再用高层模块在执行中选择和组合。
- 人形 Loco-Manip 161 篇 **#065/161** · 视觉感知驱动的人形移动操作。

## 核心机制（归纳）

### 策展导读要点

HYPERmotion 先从语言指令、相机图像/多视角观测、本体状态与关节序列恢复场景、目标或运动表征，再用PPO/RL 策略训练、VLM 语义规划/路由、全身控制器/WBC/MPC生成可执行动作命令。关键点是把任务拆成可路由的技能或专家策略，再用高层模块在执行中选择和组合。

### 方法流程图

```mermaid
flowchart LR
    Obs["语言指令/多视角观测/本体状态"] --> Rep["恢复场景/目标/运动表征"]
    Rep --> VLM["VLM 语义规划与路由 (选择/组合技能)"]
    VLM --> Exec["PPO/RL 策略 + 全身控制器 WBC/MPC"]
    Exec --> Out["可执行动作命令"]
```

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 065/161 |
| 分组 | 03 视觉感知驱动的人形移动操作 |
| 原文题目 | HYPERmotion: Learning Hybrid Behavior Planning for Autonomous Loco-manipulation |
| 机构 | （见原文） |
| 发表日期 | 2024年6月20日 |
| 论文/项目 | https://hy-motion.github.io/ |

## 评测与指标

- 本条目为 161 篇清单索引条目，**未搬运原文量化 benchmark 与实机指标**；评测口径与具体数值以原文 PDF / 项目页为准。
- 评测原始出处：[原文 / 项目页](https://hy-motion.github.io/)（见上方「核心信息」表「论文/项目」一行）。
- 横向评测对照请回到 [分类 hub](../overview/loco-manip-161-category-03-visuomotor.md) 与 [技术地图](../overview/humanoid-loco-manip-161-papers-technology-map.md)。

## 结论

**HYPERmotion 做的是混合行为规划：VLM 负责语义路由，PPO/RL 策略与 WBC/MPC 负责执行，把自主 loco-manipulation 拆成「选技能 + 组合技能」两段。**

- 起作用的是高层在执行中选择与组合技能这一机制，而非单一端到端策略；感知侧同时用语言指令、多视角观测与本体状态恢复场景、目标或运动表征。
- 本页记录的发表日期是 **2024 年 6 月**：读这条目时应把它当作这条 VLM 规划 + 全身控制路线的早期形态，而不是当前能力上界。
- 本页为 161 篇 **#065/161**（03 视觉感知驱动的人形移动操作）清单索引条目，量化 benchmark 与实机指标以 [原文 / 项目页](https://hy-motion.github.io/) 为准；分层规划本身不解决底层 WBC 鲁棒性。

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
- 原始 source：[loco_manip_161_survey_065_hypermotion.md](../../sources/papers/loco_manip_161_survey_065_hypermotion.md)

## 参考来源

- [loco_manip_161_survey_065_hypermotion.md](../../sources/papers/loco_manip_161_survey_065_hypermotion.md) — 161 篇策展摘录
- [humanoid_loco_manip_161_catalog.md](../../sources/papers/humanoid_loco_manip_161_catalog.md)
- [wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md)

## 推荐继续阅读

- [Loco-Manipulation 任务页](../tasks/loco-manipulation.md)
- 同题深读/既有实体：[paper-loco-manip-161-065-hypermotion](../entities/paper-loco-manip-161-065-hypermotion.md)
