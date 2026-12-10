---
type: entity
tags: [paper, loco-manipulation, loco-manip-161-survey, humanoid]
status: complete
updated: 2026-12-10
venue: "curated"
summary: "使用3D扩散策略的通用人形操作 主要解决数据闭环：用相机图像/多视角观测、遥操作/外骨骼数据、深度/点云/高度图采集人类操作和机器人状态，再通过ACT/行为克隆模仿学习、扩散策略/流匹配、分层技能/专家策略转成可训练、可复用的可执行动作命令。关键点是把动作生成看成条件生成问题，用扩散或流匹配在多模态动作分布里采样可执行轨迹。"
original: ../../sources/papers/loco_manip_161_survey_086_n086.md
sources:
  - ../../sources/papers/loco_manip_161_survey_086_n086.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md
  - ../../sources/papers/humanoid_loco_manip_161_catalog.md
related:
  - ../overview/humanoid-loco-manip-161-papers-technology-map.md
  - ../overview/loco-manip-161-category-03-visuomotor.md
  - ../tasks/loco-manipulation.md
---

# 使用3D扩散策略的通用人形操作

**使用3D扩散策略的通用人形操作** 收录于 [具身智能研究室 · 人形 Loco-Manip 161 篇长文](https://mp.weixin.qq.com/s/pACh9EhsISiyPGdiiR0C3A) **第 086/161** 篇，归类为 **03 视觉感知驱动的人形移动操作**。

## 一句话定义

使用3D扩散策略的通用人形操作 主要解决数据闭环：用相机图像/多视角观测、遥操作/外骨骼数据、深度/点云/高度图采集人类操作和机器人状态，再通过ACT/行为克隆模仿学习、扩散策略/流匹配、分层技能/专家策略转成可训练、可复用的可执行动作命令。关键点是把动作生成看成条件生成问题，用扩散或流匹配在多模态动作分布里采样可执行轨迹。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Loco-Manip | Loco-Manipulation | 行走与操作动力学耦合的全身任务 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制层 |
| VLA | Vision-Language-Action | 视觉-语言-动作多模态策略 |

## 为什么重要

- 使用3D扩散策略的通用人形操作 主要解决数据闭环：用相机图像/多视角观测、遥操作/外骨骼数据、深度/点云/高度图采集人类操作和机器人状态，再通过ACT/行为克隆模仿学习、扩散策略/流匹配、分层技能/专家策略转成可训练、可复用的可执行动作命令。关键点是把动作生成看成条件生成问题，用扩散或流匹配在多模态动作分布里采样可执行轨迹。
- 人形 Loco-Manip 161 篇 **#086/161** · 视觉感知驱动的人形移动操作。

## 核心机制（归纳）

### 策展导读要点

使用3D扩散策略的通用人形操作 主要解决数据闭环：用相机图像/多视角观测、遥操作/外骨骼数据、深度/点云/高度图采集人类操作和机器人状态，再通过ACT/行为克隆模仿学习、扩散策略/流匹配、分层技能/专家策略转成可训练、可复用的可执行动作命令。关键点是把动作生成看成条件生成问题，用扩散或流匹配在多模态动作分布里采样可执行轨迹。

### 方法流程图

```mermaid
flowchart LR
    Data["多视角观测/遥操作与外骨骼/深度点云与高度图"] --> Diff["ACT/行为克隆 + 3D 扩散策略/流匹配 (条件采样)"]
    Diff --> Skills["分层技能/专家策略"]
    Skills --> Out["可训练/可复用的可执行动作命令"]
    Out --> Data
```

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 086/161 |
| 分组 | 03 视觉感知驱动的人形移动操作 |
| 原文题目 | Generalizable Humanoid Manipulation with 3D Diffusion Policies |
| 机构 | Stanford University、Simon Fraser University、CMU、imitation learning data and ) enable a full-sized humanoid robot to perform useful skills in diverse real-world environments |
| 发表日期 | 2025年9月9日 |
| 论文/项目 | https://humanoid-manipulation.github.io |

## 评测与指标

- 本条目为 161 篇清单索引条目，**未搬运原文量化 benchmark 与实机指标**；评测口径与具体数值以原文 PDF / 项目页为准。
- 评测原始出处：[原文 / 项目页](https://humanoid-manipulation.github.io)（见上方「核心信息」表「论文/项目」一行）。
- 横向评测对照请回到 [分类 hub](../overview/loco-manip-161-category-03-visuomotor.md) 与 [技术地图](../overview/humanoid-loco-manip-161-papers-technology-map.md)。

## 结论

**这条目在 161 篇地图上的坐标是「用 3D 扩散策略打通人形操作的数据闭环」——本页给的是定位与方法族，不是可复现的实验结论。**

- 真正被归纳出来的机制是把动作生成当条件生成：相机图像/多视角观测、遥操作/外骨骼数据、深度/点云/高度图构成输入，经 ACT/行为克隆、扩散策略/流匹配与分层技能/专家策略，在多模态动作分布里采样可执行轨迹。
- 适用边界在 **03 视觉感知驱动的人形移动操作** 这一格：它回答「感知到动作怎么生成」，不自动解决底层 WBC 鲁棒性，须与运控/接触控制条目对照。
- 主要使用风险是溯源：本页未搬运原文量化 benchmark 与实机指标，任何数值需回 [原文 / 项目页](https://humanoid-manipulation.github.io) 核对，横向对照走 [分类 hub](../overview/loco-manip-161-category-03-visuomotor.md)。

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
- 原始 source：[loco_manip_161_survey_086_n086.md](../../sources/papers/loco_manip_161_survey_086_n086.md)

## 参考来源

- [loco_manip_161_survey_086_n086.md](../../sources/papers/loco_manip_161_survey_086_n086.md) — 161 篇策展摘录
- [humanoid_loco_manip_161_catalog.md](../../sources/papers/humanoid_loco_manip_161_catalog.md)
- [wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md)

## 推荐继续阅读

- [Loco-Manipulation 任务页](../tasks/loco-manipulation.md)
