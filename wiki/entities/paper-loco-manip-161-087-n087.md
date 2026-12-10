---
type: entity
tags: [paper, loco-manipulation, loco-manip-161-survey, humanoid]
status: complete
updated: 2026-12-10
venue: "curated"
summary: "这篇工作主要解决数据闭环：用相机图像/多视角观测、遥操作/外骨骼数据采集人类操作和机器人状态，再通过ACT/行为克隆模仿学习、扩散策略/流匹配转成可训练、可复用的可执行动作命令。关键点是把动作生成看成条件生成问题，用扩散或流匹配在多模态动作分布里采样可执行轨迹。"
original: ../../sources/papers/loco_manip_161_survey_087_n087.md
sources:
  - ../../sources/papers/loco_manip_161_survey_087_n087.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md
  - ../../sources/papers/humanoid_loco_manip_161_catalog.md
related:
  - ../overview/humanoid-loco-manip-161-papers-technology-map.md
  - ../overview/loco-manip-161-category-03-visuomotor.md
  - ../tasks/loco-manipulation.md
---

# 具有选择策略的协调人形操作

**具有选择策略的协调人形操作** 收录于 [具身智能研究室 · 人形 Loco-Manip 161 篇长文](https://mp.weixin.qq.com/s/pACh9EhsISiyPGdiiR0C3A) **第 087/161** 篇，归类为 **03 视觉感知驱动的人形移动操作**。

## 一句话定义

这篇工作主要解决数据闭环：用相机图像/多视角观测、遥操作/外骨骼数据采集人类操作和机器人状态，再通过ACT/行为克隆模仿学习、扩散策略/流匹配转成可训练、可复用的可执行动作命令。关键点是把动作生成看成条件生成问题，用扩散或流匹配在多模态动作分布里采样可执行轨迹。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Loco-Manip | Loco-Manipulation | 行走与操作动力学耦合的全身任务 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制层 |
| VLA | Vision-Language-Action | 视觉-语言-动作多模态策略 |

## 为什么重要

- 这篇工作主要解决数据闭环：用相机图像/多视角观测、遥操作/外骨骼数据采集人类操作和机器人状态，再通过ACT/行为克隆模仿学习、扩散策略/流匹配转成可训练、可复用的可执行动作命令。关键点是把动作生成看成条件生成问题，用扩散或流匹配在多模态动作分布里采样可执行轨迹。
- 人形 Loco-Manip 161 篇 **#087/161** · 视觉感知驱动的人形移动操作。

## 核心机制（归纳）

### 策展导读要点

这篇工作主要解决数据闭环：用相机图像/多视角观测、遥操作/外骨骼数据采集人类操作和机器人状态，再通过ACT/行为克隆模仿学习、扩散策略/流匹配转成可训练、可复用的可执行动作命令。关键点是把动作生成看成条件生成问题，用扩散或流匹配在多模态动作分布里采样可执行轨迹。

### 方法流程图

```mermaid
flowchart LR
    Obs["相机图像与多视角观测 / 遥操作与外骨骼采数"] --> State["人类操作与机器人状态数据"]
    State --> Policy["ACT 与行为克隆 / 扩散策略与流匹配 (多模态条件采样)"]
    Policy --> Cmd["可执行动作命令 (可训练 / 可复用)"]
    Cmd --> Obs
```

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 087/161 |
| 分组 | 03 视觉感知驱动的人形移动操作 |
| 原文题目 | Coordinated Humanoid Manipulation with Choice Policies |
| 机构 | UC Berkeley |
| 发表日期 | 2025年12月31日 |
| 论文/项目 | https://choice-policy.github.io |

## 评测与指标

- 本条目为 161 篇清单索引条目，**未搬运原文量化 benchmark 与实机指标**；评测口径与具体数值以原文 PDF / 项目页为准。
- 评测原始出处：[原文 / 项目页](https://choice-policy.github.io)（见上方「核心信息」表「论文/项目」一行）。
- 横向评测对照请回到 [分类 hub](../overview/loco-manip-161-category-03-visuomotor.md) 与 [技术地图](../overview/humanoid-loco-manip-161-papers-technology-map.md)。

## 结论

**这是一条「采集—模仿—生成」的数据闭环工作：把协调的人形操作动作当成条件生成问题来采样，而不是去改底层控制器。**

- 真正起作用的是条件生成这一步：用扩散/流匹配在多模态动作分布里采样可执行轨迹，而不是让行为克隆把多解动作平均掉。
- 能力上限压在采集通道上：相机图像/多视角观测与遥操作/外骨骼数据既是输入，也是这套闭环的瓶颈。
- 适用边界在 **03 视觉感知驱动的人形移动操作** 这一层；它不自动解决底层 WBC 鲁棒性，须与运控/接触控制工作对照。
- 本页是 161 篇清单索引条目，未搬运原文量化 benchmark 与实机指标；判断有效性必须回到 [原文 / 项目页](https://choice-policy.github.io)。
- 横向定位回到 [分类 hub](../overview/loco-manip-161-category-03-visuomotor.md) 与 [技术地图](../overview/humanoid-loco-manip-161-papers-technology-map.md)。

## 与其他工作对比

- 与 [humanoid-loco-manip-161-papers-technology-map](../overview/humanoid-loco-manip-161-papers-technology-map.md)、[loco-manip-161-category-03-visuomotor](../overview/loco-manip-161-category-03-visuomotor.md)、[loco-manipulation](../tasks/loco-manipulation.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 常见误区与局限

1. 161 篇策展条目提供 **地图坐标**；量化 benchmark 与实机指标以原文 PDF / 项目页为准。
2. Loco-manip 单篇工作不自动解决 **底层 WBC 鲁棒性**；须与运控/接触控制对照。

## 关联页面

- [模仿学习](../methods/imitation-learning.md) — 延伸阅读，了解从示范或参考动作学习。

## 关联页面

- 技术地图：[humanoid-loco-manip-161-papers-technology-map.md](../overview/humanoid-loco-manip-161-papers-technology-map.md)
- 分类 hub：[loco-manip-161-category-03-visuomotor.md](../overview/loco-manip-161-category-03-visuomotor.md)
- 原始 source：[loco_manip_161_survey_087_n087.md](../../sources/papers/loco_manip_161_survey_087_n087.md)

## 参考来源

- [loco_manip_161_survey_087_n087.md](../../sources/papers/loco_manip_161_survey_087_n087.md) — 161 篇策展摘录
- [humanoid_loco_manip_161_catalog.md](../../sources/papers/humanoid_loco_manip_161_catalog.md)
- [wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md)

## 推荐继续阅读

- [Loco-Manipulation 任务页](../tasks/loco-manipulation.md)
