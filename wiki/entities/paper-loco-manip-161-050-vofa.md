---
type: entity
tags: [paper, loco-manipulation, loco-manip-161-survey, humanoid]
status: complete
updated: 2026-12-10
venue: "curated"
summary: "VOFA 把相机图像/多视角观测、本体状态与关节序列、仿真交互数据转成可跟踪的身体目标，并通过扩散策略/流匹配、全身控制器/WBC/MPC、分层技能/专家策略训练或组合全身策略，最终输出全身轨迹/动作序列、低层控制器目标、导航/到达目标。关键点是把动作生成看成条件生成问题，用扩散或流匹配在多模态动作分布里采样可执行轨迹。"
original: ../../sources/papers/loco_manip_161_survey_050_vofa.md
sources:
  - ../../sources/papers/loco_manip_161_survey_050_vofa.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md
  - ../../sources/papers/humanoid_loco_manip_161_catalog.md
related:
  - ../overview/humanoid-loco-manip-161-papers-technology-map.md
  - ../overview/loco-manip-161-category-02-upper-body-interface.md
  - ../tasks/loco-manipulation.md
---

# VOFA

**VOFA** 收录于 [具身智能研究室 · 人形 Loco-Manip 161 篇长文](https://mp.weixin.qq.com/s/pACh9EhsISiyPGdiiR0C3A) **第 050/161** 篇，归类为 **02 上半身中心控制与移动操作接口**。

## 一句话定义

VOFA 把相机图像/多视角观测、本体状态与关节序列、仿真交互数据转成可跟踪的身体目标，并通过扩散策略/流匹配、全身控制器/WBC/MPC、分层技能/专家策略训练或组合全身策略，最终输出全身轨迹/动作序列、低层控制器目标、导航/到达目标。关键点是把动作生成看成条件生成问题，用扩散或流匹配在多模态动作分布里采样可执行轨迹。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Loco-Manip | Loco-Manipulation | 行走与操作动力学耦合的全身任务 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制层 |
| VLA | Vision-Language-Action | 视觉-语言-动作多模态策略 |

## 为什么重要

- VOFA 把相机图像/多视角观测、本体状态与关节序列、仿真交互数据转成可跟踪的身体目标，并通过扩散策略/流匹配、全身控制器/WBC/MPC、分层技能/专家策略训练或组合全身策略，最终输出全身轨迹/动作序列、低层控制器目标、导航/到达目标。关键点是把动作生成看成条件生成问题，用扩散或流匹配在多模态动作分布里采样可执行轨迹。
- 人形 Loco-Manip 161 篇 **#050/161** · 上半身中心控制与移动操作接口。

## 核心机制（归纳）

### 策展导读要点

VOFA 把相机图像/多视角观测、本体状态与关节序列、仿真交互数据转成可跟踪的身体目标，并通过扩散策略/流匹配、全身控制器/WBC/MPC、分层技能/专家策略训练或组合全身策略，最终输出全身轨迹/动作序列、低层控制器目标、导航/到达目标。关键点是把动作生成看成条件生成问题，用扩散或流匹配在多模态动作分布里采样可执行轨迹。

### 方法流程图

```mermaid
flowchart LR
    In["多视角观测/本体状态/仿真交互数据"] --> Target["可跟踪身体目标"]
    Target --> Gen["扩散策略/流匹配 (多模态分布条件采样)"]
    Gen --> Ctrl["分层技能 + WBC/MPC (力自适应控制)"]
    Ctrl --> Out["全身轨迹/低层控制器/导航与到达目标"]
```

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 050/161 |
| 分组 | 02 上半身中心控制与移动操作接口 |
| 原文题目 | VOFA: Visual Object Goal Pushing with Force-Adaptive Control for Humanoids |
| 机构 | Department of Computer Science, The University of Texas at Austin |
| 发表日期 | 2026年5月6日 |
| 论文/项目 | （见原文） |

## 评测与指标

- 本条目为 161 篇清单索引条目，**未搬运原文量化 benchmark 与实机指标**；评测口径与具体数值以原文 PDF / 项目页为准。
- 评测原始出处：原文 / 项目页（见综述原文）（见上方「核心信息」表「论文/项目」一行）。
- 横向评测对照请回到 [分类 hub](../overview/loco-manip-161-category-02-upper-body-interface.md) 与 [技术地图](../overview/humanoid-loco-manip-161-papers-technology-map.md)。

## 结论

**VOFA 面向的是「把物体推到视觉目标」这类接触主导任务：动作生成被当成条件生成问题，在多模态动作分布里采样可执行轨迹，再交由力自适应的全身控制承接接触。**

- 它跨了移动与操作两段而非纯上肢策略：输出同时包含全身轨迹/动作序列、低层控制器目标与 **导航/到达目标**，输入则是多视角观测 + 本体状态 + 仿真交互数据。
- 组合方式是扩散/流匹配 + WBC/MPC + 分层技能/专家策略的叠加，取舍在于生成侧的多模态性要靠下游控制器兜住可执行性。
- 本页为 161 篇 **#050/161**（02 上半身中心控制与移动操作接口）清单索引条目，且未记录可用的项目页链接，量化 benchmark 与实机指标须回到原文 PDF。

## 与其他工作对比

- 与 [humanoid-loco-manip-161-papers-technology-map](../overview/humanoid-loco-manip-161-papers-technology-map.md)、[loco-manip-161-category-02-upper-body-interface](../overview/loco-manip-161-category-02-upper-body-interface.md)、[loco-manipulation](../tasks/loco-manipulation.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 常见误区与局限

1. 161 篇策展条目提供 **地图坐标**；量化 benchmark 与实机指标以原文 PDF / 项目页为准。
2. Loco-manip 单篇工作不自动解决 **底层 WBC 鲁棒性**；须与运控/接触控制对照。

## 关联页面

- [扩散策略](../methods/diffusion-policy.md) — 延伸阅读，了解条件动作生成。

## 关联页面

- 技术地图：[humanoid-loco-manip-161-papers-technology-map.md](../overview/humanoid-loco-manip-161-papers-technology-map.md)
- 分类 hub：[loco-manip-161-category-02-upper-body-interface.md](../overview/loco-manip-161-category-02-upper-body-interface.md)
- 原始 source：[loco_manip_161_survey_050_vofa.md](../../sources/papers/loco_manip_161_survey_050_vofa.md)

## 参考来源

- [loco_manip_161_survey_050_vofa.md](../../sources/papers/loco_manip_161_survey_050_vofa.md) — 161 篇策展摘录
- [humanoid_loco_manip_161_catalog.md](../../sources/papers/humanoid_loco_manip_161_catalog.md)
- [wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md)

## 推荐继续阅读

- [Loco-Manipulation 任务页](../tasks/loco-manipulation.md)
