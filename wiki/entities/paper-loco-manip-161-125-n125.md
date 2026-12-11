---
type: entity
tags: [paper, loco-manipulation, loco-manip-161-survey, humanoid]
status: complete
updated: 2026-12-10
venue: "curated"
summary: "这篇工作先从相机图像/多视角观测、本体状态与关节序列、仿真交互数据恢复场景、目标或运动表征，再用教师-学生知识迁移、PPO/RL 策略训练、全身控制器/WBC/MPC生成可执行动作命令。关键点是用特权信息训练教师策略，再把能力蒸馏到只能使用部署观测的学生策略。"
original: ../../sources/papers/loco_manip_161_survey_125_n125.md
sources:
  - ../../sources/papers/loco_manip_161_survey_125_n125.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md
  - ../../sources/papers/humanoid_loco_manip_161_catalog.md
related:
  - ../overview/humanoid-loco-manip-161-papers-technology-map.md
  - ../overview/loco-manip-161-category-06-contact-tasks.md
  - ../tasks/loco-manipulation.md
---

# 学习人形机器人视觉驱动的反应式足球技能

**学习人形机器人视觉驱动的反应式足球技能** 收录于 [具身智能研究室 · 人形 Loco-Manip 161 篇长文](https://mp.weixin.qq.com/s/pACh9EhsISiyPGdiiR0C3A) **第 125/161** 篇，归类为 **06 特殊任务、接触规划与视觉闭环**。

## 一句话定义

这篇工作先从相机图像/多视角观测、本体状态与关节序列、仿真交互数据恢复场景、目标或运动表征，再用教师-学生知识迁移、PPO/RL 策略训练、全身控制器/WBC/MPC生成可执行动作命令。关键点是用特权信息训练教师策略，再把能力蒸馏到只能使用部署观测的学生策略。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Loco-Manip | Loco-Manipulation | 行走与操作动力学耦合的全身任务 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制层 |
| VLA | Vision-Language-Action | 视觉-语言-动作多模态策略 |

## 为什么重要

- 这篇工作先从相机图像/多视角观测、本体状态与关节序列、仿真交互数据恢复场景、目标或运动表征，再用教师-学生知识迁移、PPO/RL 策略训练、全身控制器/WBC/MPC生成可执行动作命令。关键点是用特权信息训练教师策略，再把能力蒸馏到只能使用部署观测的学生策略。
- 人形 Loco-Manip 161 篇 **#125/161** · 特殊任务、接触规划与视觉闭环。

## 核心机制（归纳）

### 策展导读要点

这篇工作先从相机图像/多视角观测、本体状态与关节序列、仿真交互数据恢复场景、目标或运动表征，再用教师-学生知识迁移、PPO/RL 策略训练、全身控制器/WBC/MPC生成可执行动作命令。关键点是用特权信息训练教师策略，再把能力蒸馏到只能使用部署观测的学生策略。

### 方法流程图

```mermaid
flowchart TD
    Sim["仿真交互数据与特权信息"] --> Teacher["PPO/RL 训练特权教师策略"]
    DeployObs["带噪部署观测 (相机图像与多视角 / 本体状态与关节)"] --> Student["学生策略 (仅用部署观测)"]
    Teacher -->|"教师-学生知识迁移蒸馏"| Student
    Student --> WBC["全身控制器 WBC 与 MPC"]
    WBC --> Out["可执行动作命令"]
```

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 125/161 |
| 分组 | 06 特殊任务、接触规划与视觉闭环 |
| 原文题目 | Learning Agile Striker Skills for Humanoid Soccer Robots from Noisy Sensory Input |
| 机构 | Department of Computer Science, The University of Texas at Austin、Sony AI |
| 发表日期 | 2026年5月10日 |
| 论文/项目 | https://humanoidsoccer.github.io |

## 评测与指标

- 本条目为 161 篇清单索引条目，**未搬运原文量化 benchmark 与实机指标**；评测口径与具体数值以原文 PDF / 项目页为准。
- 评测原始出处：[原文 / 项目页](https://humanoidsoccer.github.io)（见上方「核心信息」表「论文/项目」一行）。
- 横向评测对照请回到 [分类 hub](../overview/loco-manip-161-category-06-contact-tasks.md) 与 [技术地图](../overview/humanoid-loco-manip-161-papers-technology-map.md)。

## 结论

**这篇的命题不是「怎么踢得更快」，而是「观测有噪声时还能不能敏捷」：用特权信息教师加学生蒸馏，把仿真里的理想状态换成部署时真拿得到的带噪观测。**

- 真正起作用的是教师-学生知识迁移这一层：教师用特权信息训练，学生只依赖部署观测，再由 PPO/RL 与 WBC/MPC 输出可执行命令。
- 前提是仿真交互数据能覆盖真实的噪声分布；噪声模型与实机不匹配时，蒸馏带来的鲁棒性会明显打折。
- 足球射门属于窄域接触任务（06 特殊任务、接触规划与视觉闭环坐标），不等价于通用移动操作能力。
- 有公开项目页；本页为清单索引条目，量化 benchmark 与实机指标以原文 PDF / 项目页为准。

## 与其他工作对比

- 与 [humanoid-loco-manip-161-papers-technology-map](../overview/humanoid-loco-manip-161-papers-technology-map.md)、[loco-manip-161-category-06-contact-tasks](../overview/loco-manip-161-category-06-contact-tasks.md)、[loco-manipulation](../tasks/loco-manipulation.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 常见误区与局限

1. 161 篇策展条目提供 **地图坐标**；量化 benchmark 与实机指标以原文 PDF / 项目页为准。
2. Loco-manip 单篇工作不自动解决 **底层 WBC 鲁棒性**；须与运控/接触控制对照。

## 关联页面

- [策略优化](../methods/policy-optimization.md) — 延伸阅读，了解策略学习的优化目标。

## 关联页面

- 技术地图：[humanoid-loco-manip-161-papers-technology-map.md](../overview/humanoid-loco-manip-161-papers-technology-map.md)
- 分类 hub：[loco-manip-161-category-06-contact-tasks.md](../overview/loco-manip-161-category-06-contact-tasks.md)
- 原始 source：[loco_manip_161_survey_125_n125.md](../../sources/papers/loco_manip_161_survey_125_n125.md)

## 参考来源

- [loco_manip_161_survey_125_n125.md](../../sources/papers/loco_manip_161_survey_125_n125.md) — 161 篇策展摘录
- [humanoid_loco_manip_161_catalog.md](../../sources/papers/humanoid_loco_manip_161_catalog.md)
- [wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md)

## 推荐继续阅读

- [Loco-Manipulation 任务页](../tasks/loco-manipulation.md)
