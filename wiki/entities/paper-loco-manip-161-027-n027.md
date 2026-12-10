---
type: entity
tags: [paper, loco-manipulation, loco-manip-161-survey, humanoid]
status: complete
updated: 2026-12-10
venue: "curated"
summary: "这篇工作主要解决数据闭环：用本体状态与关节序列、遥操作/外骨骼数据、仿真交互数据采集人类操作和机器人状态，再通过教师-学生知识迁移、扩散策略/流匹配、全身控制器/WBC/MPC转成可训练、可复用的全身轨迹/动作序列、低层控制器目标。关键点是用特权信息训练教师策略，再把能力蒸馏到只能使用部署观测的学生策略。"
original: ../../sources/papers/loco_manip_161_survey_027_n027.md
sources:
  - ../../sources/papers/loco_manip_161_survey_027_n027.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md
  - ../../sources/papers/humanoid_loco_manip_161_catalog.md
related:
  - ../overview/humanoid-loco-manip-161-papers-technology-map.md
  - ../overview/loco-manip-161-category-01-motion-base-wbt.md
  - ../tasks/loco-manipulation.md
---

# 人形机器人行为基础模型

**人形机器人行为基础模型** 收录于 [具身智能研究室 · 人形 Loco-Manip 161 篇长文](https://mp.weixin.qq.com/s/pACh9EhsISiyPGdiiR0C3A) **第 027/161** 篇，归类为 **01 运控基座与通用全身跟踪**。

## 一句话定义

这篇工作主要解决数据闭环：用本体状态与关节序列、遥操作/外骨骼数据、仿真交互数据采集人类操作和机器人状态，再通过教师-学生知识迁移、扩散策略/流匹配、全身控制器/WBC/MPC转成可训练、可复用的全身轨迹/动作序列、低层控制器目标。关键点是用特权信息训练教师策略，再把能力蒸馏到只能使用部署观测的学生策略。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Loco-Manip | Loco-Manipulation | 行走与操作动力学耦合的全身任务 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制层 |
| VLA | Vision-Language-Action | 视觉-语言-动作多模态策略 |

## 为什么重要

- 这篇工作主要解决数据闭环：用本体状态与关节序列、遥操作/外骨骼数据、仿真交互数据采集人类操作和机器人状态，再通过教师-学生知识迁移、扩散策略/流匹配、全身控制器/WBC/MPC转成可训练、可复用的全身轨迹/动作序列、低层控制器目标。关键点是用特权信息训练教师策略，再把能力蒸馏到只能使用部署观测的学生策略。
- 人形 Loco-Manip 161 篇 **#027/161** · 运控基座与通用全身跟踪。

## 核心机制（归纳）

### 策展导读要点

这篇工作主要解决数据闭环：用本体状态与关节序列、遥操作/外骨骼数据、仿真交互数据采集人类操作和机器人状态，再通过教师-学生知识迁移、扩散策略/流匹配、全身控制器/WBC/MPC转成可训练、可复用的全身轨迹/动作序列、低层控制器目标。关键点是用特权信息训练教师策略，再把能力蒸馏到只能使用部署观测的学生策略。

### 方法流程图

```mermaid
flowchart LR
    Data["本体状态/遥操作与外骨骼/仿真交互数据"] --> Teacher["特权信息教师策略训练"]
    Teacher --> Policy["教师-学生迁移 + 扩散/流匹配 + WBC/MPC"]
    Policy --> Student["部署观测学生策略"]
    Student --> Out["可复用全身轨迹/动作序列与低层控制器目标"]
```

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 027/161 |
| 分组 | 01 运控基座与通用全身跟踪 |
| 原文题目 | Behavior Foundation Model for Humanoid Robots |
| 机构 | Peking University、The Chinese University of Hong Kong, Shenzhen、Shanghai Jiaotong University、Fudan University |
| 发表日期 | 2025年9月17日 |
| 论文/项目 | https://bfm4humanoid.github.io |

## 评测与指标

- 本条目为 161 篇清单索引条目，**未搬运原文量化 benchmark 与实机指标**；评测口径与具体数值以原文 PDF / 项目页为准。
- 评测原始出处：[原文 / 项目页](https://bfm4humanoid.github.io)（见上方「核心信息」表「论文/项目」一行）。
- 横向评测对照请回到 [分类 hub](../overview/loco-manip-161-category-01-motion-base-wbt.md) 与 [技术地图](../overview/humanoid-loco-manip-161-papers-technology-map.md)。

## 结论

**这篇把人形行为基础模型的瓶颈定位在数据闭环：先把遥操作/外骨骼与仿真交互数据收成统一的状态–动作语料，再靠特权信息教师蒸馏出只依赖部署观测的学生策略。**

- 真正的关键一步是 **特权教师 → 部署观测学生**：它决定了仿真里唾手可得的信息如何折算成真机可执行的策略，也是「基础模型」能否落到本体上的分界。
- 数据侧与控制侧被放在同一条链上（本体状态与关节序列、遥操作/外骨骼、仿真交互 → 教师–学生迁移、扩散策略/流匹配、WBC/MPC），产出是可复用的全身轨迹与低层控制器目标。
- 本页为 161 篇 **#027/161**（01 运控基座与通用全身跟踪）清单索引条目，量化 benchmark 与实机指标以 [原文 / 项目页](https://bfm4humanoid.github.io) 为准；单篇工作不自动解决底层 WBC 鲁棒性。

## 与其他工作对比

- 与 [humanoid-loco-manip-161-papers-technology-map](../overview/humanoid-loco-manip-161-papers-technology-map.md)、[loco-manip-161-category-01-motion-base-wbt](../overview/loco-manip-161-category-01-motion-base-wbt.md)、[loco-manipulation](../tasks/loco-manipulation.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 常见误区与局限

1. 161 篇策展条目提供 **地图坐标**；量化 benchmark 与实机指标以原文 PDF / 项目页为准。
2. Loco-manip 单篇工作不自动解决 **底层 WBC 鲁棒性**；须与运控/接触控制对照。

## 关联页面

- [扩散策略](../methods/diffusion-policy.md) — 延伸阅读，了解条件动作生成。

## 关联页面

- 技术地图：[humanoid-loco-manip-161-papers-technology-map.md](../overview/humanoid-loco-manip-161-papers-technology-map.md)
- 分类 hub：[loco-manip-161-category-01-motion-base-wbt.md](../overview/loco-manip-161-category-01-motion-base-wbt.md)
- 原始 source：[loco_manip_161_survey_027_n027.md](../../sources/papers/loco_manip_161_survey_027_n027.md)

## 参考来源

- [loco_manip_161_survey_027_n027.md](../../sources/papers/loco_manip_161_survey_027_n027.md) — 161 篇策展摘录
- [humanoid_loco_manip_161_catalog.md](../../sources/papers/humanoid_loco_manip_161_catalog.md)
- [wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md)

## 推荐继续阅读

- [Loco-Manipulation 任务页](../tasks/loco-manipulation.md)
