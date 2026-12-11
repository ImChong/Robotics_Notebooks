---
type: entity
tags: [paper, loco-manipulation, loco-manip-161-survey, humanoid]
status: complete
updated: 2026-12-10
venue: "curated"
summary: "这篇工作先从相机图像/多视角观测、本体状态与关节序列、深度/点云/高度图恢复场景、目标或运动表征，再用扩散策略/流匹配、IK/动作重定向生成关节位置/力矩命令、地形/场景表征。关键点是把动作生成看成条件生成问题，用扩散或流匹配在多模态动作分布里采样可执行轨迹。"
original: ../../sources/papers/loco_manip_161_survey_088_n088.md
sources:
  - ../../sources/papers/loco_manip_161_survey_088_n088.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md
  - ../../sources/papers/humanoid_loco_manip_161_catalog.md
related:
  - ../overview/humanoid-loco-manip-161-papers-technology-map.md
  - ../overview/loco-manip-161-category-03-visuomotor.md
  - ../tasks/loco-manipulation.md
---

# 基于基础模型的自主人形抓取快速部署管道

**基于基础模型的自主人形抓取快速部署管道** 收录于 [具身智能研究室 · 人形 Loco-Manip 161 篇长文](https://mp.weixin.qq.com/s/pACh9EhsISiyPGdiiR0C3A) **第 088/161** 篇，归类为 **03 视觉感知驱动的人形移动操作**。

## 一句话定义

这篇工作先从相机图像/多视角观测、本体状态与关节序列、深度/点云/高度图恢复场景、目标或运动表征，再用扩散策略/流匹配、IK/动作重定向生成关节位置/力矩命令、地形/场景表征。关键点是把动作生成看成条件生成问题，用扩散或流匹配在多模态动作分布里采样可执行轨迹。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Loco-Manip | Loco-Manipulation | 行走与操作动力学耦合的全身任务 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制层 |
| VLA | Vision-Language-Action | 视觉-语言-动作多模态策略 |

## 为什么重要

- 这篇工作先从相机图像/多视角观测、本体状态与关节序列、深度/点云/高度图恢复场景、目标或运动表征，再用扩散策略/流匹配、IK/动作重定向生成关节位置/力矩命令、地形/场景表征。关键点是把动作生成看成条件生成问题，用扩散或流匹配在多模态动作分布里采样可执行轨迹。
- 人形 Loco-Manip 161 篇 **#088/161** · 视觉感知驱动的人形移动操作。

## 核心机制（归纳）

### 策展导读要点

这篇工作先从相机图像/多视角观测、本体状态与关节序列、深度/点云/高度图恢复场景、目标或运动表征，再用扩散策略/流匹配、IK/动作重定向生成关节位置/力矩命令、地形/场景表征。关键点是把动作生成看成条件生成问题，用扩散或流匹配在多模态动作分布里采样可执行轨迹。

### 方法流程图

```mermaid
flowchart LR
    In["相机图像与多视角 / 本体状态 / 深度点云高度图"] --> Repr["基础模型场景、目标与运动表征恢复"]
    Repr --> Gen["扩散策略与流匹配 (多模态条件采样)"]
    Gen --> IK["IK 与动作重定向"]
    IK --> Out["关节位置与力矩命令 / 地形与场景表征"]
```

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 088/161 |
| 分组 | 03 视觉感知驱动的人形移动操作 |
| 原文题目 | A Rapid Deployment Pipeline for Autonomous Humanoid Grasping Based on Foundation Models |
| 机构 | reconstruction systems such as Meta SAM、D [] can gen- |
| 发表日期 | 2026年4月19日 |
| 论文/项目 | https://linqi-ye.github.io/video/ |

## 评测与指标

- 本条目为 161 篇清单索引条目，**未搬运原文量化 benchmark 与实机指标**；评测口径与具体数值以原文 PDF / 项目页为准。
- 评测原始出处：[原文 / 项目页](https://linqi-ye.github.io/video/)（见上方「核心信息」表「论文/项目」一行）。
- 横向评测对照请回到 [分类 hub](../overview/loco-manip-161-category-03-visuomotor.md) 与 [技术地图](../overview/humanoid-loco-manip-161-papers-technology-map.md)。

## 结论

**这篇的重点是「快速部署」而不是新算法：用基础模型打通感知到抓取的链路，动作侧交给条件生成加 IK/重定向落到关节命令。**

- 关键机制是把动作生成当条件生成问题：用扩散策略/流匹配在多模态动作分布里采样可执行轨迹，再经 IK/动作重定向输出关节位置或力矩命令。
- 输入侧同时依赖图像/多视角观测、本体状态与深度/点云/高度图，这几路观测齐备是它「快速部署」成立的前提。
- 边界与证据：本条目为清单索引条目，未搬运量化指标，「核心信息」表个别字段来自原文自动摘录，须回项目页 <https://linqi-ye.github.io/video/> 核对。

## 与其他工作对比

- 与 [humanoid-loco-manip-161-papers-technology-map](../overview/humanoid-loco-manip-161-papers-technology-map.md)、[loco-manip-161-category-03-visuomotor](../overview/loco-manip-161-category-03-visuomotor.md)、[loco-manipulation](../tasks/loco-manipulation.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 常见误区与局限

1. 161 篇策展条目提供 **地图坐标**；量化 benchmark 与实机指标以原文 PDF / 项目页为准。
2. Loco-manip 单篇工作不自动解决 **底层 WBC 鲁棒性**；须与运控/接触控制对照。

## 关联页面

- [机器人操作](../tasks/manipulation.md) — 延伸阅读，对照机器人操作任务。

## 关联页面

- 技术地图：[humanoid-loco-manip-161-papers-technology-map.md](../overview/humanoid-loco-manip-161-papers-technology-map.md)
- 分类 hub：[loco-manip-161-category-03-visuomotor.md](../overview/loco-manip-161-category-03-visuomotor.md)
- 原始 source：[loco_manip_161_survey_088_n088.md](../../sources/papers/loco_manip_161_survey_088_n088.md)

## 参考来源

- [loco_manip_161_survey_088_n088.md](../../sources/papers/loco_manip_161_survey_088_n088.md) — 161 篇策展摘录
- [humanoid_loco_manip_161_catalog.md](../../sources/papers/humanoid_loco_manip_161_catalog.md)
- [wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md)

## 推荐继续阅读

- [Loco-Manipulation 任务页](../tasks/loco-manipulation.md)
