---
type: entity
tags: [paper, loco-manipulation, loco-manip-161-survey, humanoid]
status: complete
updated: 2026-12-10
venue: "curated"
summary: "Cybo-Waiter 先从语言指令、相机图像/多视角观测恢复场景、目标或运动表征，再用扩散策略/流匹配、VLM 语义规划/路由、闭环纠错/人类干预生成全身轨迹/动作序列。关键点是把动作生成看成条件生成问题，用扩散或流匹配在多模态动作分布里采样可执行轨迹。"
original: ../../sources/papers/loco_manip_161_survey_058_cybo-waiter.md
sources:
  - ../../sources/papers/loco_manip_161_survey_058_cybo-waiter.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md
  - ../../sources/papers/humanoid_loco_manip_161_catalog.md
related:
  - ../overview/humanoid-loco-manip-161-papers-technology-map.md
  - ../overview/loco-manip-161-category-03-visuomotor.md
  - ../tasks/loco-manipulation.md
---

# Cybo-Waiter

**Cybo-Waiter** 收录于 [具身智能研究室 · 人形 Loco-Manip 161 篇长文](https://mp.weixin.qq.com/s/pACh9EhsISiyPGdiiR0C3A) **第 058/161** 篇，归类为 **03 视觉感知驱动的人形移动操作**。

## 一句话定义

Cybo-Waiter 先从语言指令、相机图像/多视角观测恢复场景、目标或运动表征，再用扩散策略/流匹配、VLM 语义规划/路由、闭环纠错/人类干预生成全身轨迹/动作序列。关键点是把动作生成看成条件生成问题，用扩散或流匹配在多模态动作分布里采样可执行轨迹。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Loco-Manip | Loco-Manipulation | 行走与操作动力学耦合的全身任务 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制层 |
| VLA | Vision-Language-Action | 视觉-语言-动作多模态策略 |

## 为什么重要

- Cybo-Waiter 先从语言指令、相机图像/多视角观测恢复场景、目标或运动表征，再用扩散策略/流匹配、VLM 语义规划/路由、闭环纠错/人类干预生成全身轨迹/动作序列。关键点是把动作生成看成条件生成问题，用扩散或流匹配在多模态动作分布里采样可执行轨迹。
- 人形 Loco-Manip 161 篇 **#058/161** · 视觉感知驱动的人形移动操作。

## 核心机制（归纳）

### 策展导读要点

Cybo-Waiter 先从语言指令、相机图像/多视角观测恢复场景、目标或运动表征，再用扩散策略/流匹配、VLM 语义规划/路由、闭环纠错/人类干预生成全身轨迹/动作序列。关键点是把动作生成看成条件生成问题，用扩散或流匹配在多模态动作分布里采样可执行轨迹。

### 方法流程图

```mermaid
flowchart LR
    In["语言指令 + 相机图像/多视角观测"] --> Rep["恢复场景/目标/运动表征"]
    Rep --> VLM["VLM 语义规划与路由"]
    VLM --> Gen["扩散策略/流匹配 (条件生成动作轨迹)"]
    Gen --> Out["全身轨迹/动作序列"]
    Out --> Loop["闭环纠错与人类干预"]
    Loop --> VLM
```

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 058/161 |
| 分组 | 03 视觉感知驱动的人形移动操作 |
| 原文题目 | Cybo-Waiter: A Physical Agentic Framework for Humanoid Whole-Body Locomotion-Manipulation |
| 机构 | Beihang University, Beijing, China、Tianjin University, Tianjin, China、University of Science and Technology of China, Hefei, China、Zhongguancun Institute of Artificial Intelligence, Beijing, China |
| 发表日期 | 2026年3月11日 |
| 论文/项目 | （见原文） |

## 评测与指标

- 本条目为 161 篇清单索引条目，**未搬运原文量化 benchmark 与实机指标**；评测口径与具体数值以原文 PDF / 项目页为准。
- 评测原始出处：原文 / 项目页（见综述原文）（见上方「核心信息」表「论文/项目」一行）。
- 横向评测对照请回到 [分类 hub](../overview/loco-manip-161-category-03-visuomotor.md) 与 [技术地图](../overview/humanoid-loco-manip-161-papers-technology-map.md)。

## 结论

**Cybo-Waiter 走的是 agentic 框架路线：语言指令进来、VLM 做语义规划与路由、扩散/流匹配出动作、闭环纠错与人类干预兜底——它组织的是一条完整执行链路，而不是单个策略。**

- 真正起作用的是 **闭环纠错 + 人类干预** 这一环：动作由扩散/流匹配在多模态分布里采样，链路靠执行期纠正来保证完成，而非指望单次生成即正确。
- 输入接口是 **语言指令 + 相机图像/多视角观测**，适用面是有明确语义指令的视觉驱动人形移动操作。
- 本页为 161 篇清单索引条目，且「论文/项目」一栏标注（见原文）；量化 benchmark 与实机指标以原文 PDF 为准。

## 与其他工作对比

- 与 [humanoid-loco-manip-161-papers-technology-map](../overview/humanoid-loco-manip-161-papers-technology-map.md)、[loco-manip-161-category-03-visuomotor](../overview/loco-manip-161-category-03-visuomotor.md)、[loco-manipulation](../tasks/loco-manipulation.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 常见误区与局限

1. 161 篇策展条目提供 **地图坐标**；量化 benchmark 与实机指标以原文 PDF / 项目页为准。
2. Loco-manip 单篇工作不自动解决 **底层 WBC 鲁棒性**；须与运控/接触控制对照。

## 关联页面

- [扩散策略](../methods/diffusion-policy.md) — 延伸阅读，了解条件动作生成。

## 关联页面

- 技术地图：[humanoid-loco-manip-161-papers-technology-map.md](../overview/humanoid-loco-manip-161-papers-technology-map.md)
- 分类 hub：[loco-manip-161-category-03-visuomotor.md](../overview/loco-manip-161-category-03-visuomotor.md)
- 原始 source：[loco_manip_161_survey_058_cybo-waiter.md](../../sources/papers/loco_manip_161_survey_058_cybo-waiter.md)

## 参考来源

- [loco_manip_161_survey_058_cybo-waiter.md](../../sources/papers/loco_manip_161_survey_058_cybo-waiter.md) — 161 篇策展摘录
- [humanoid_loco_manip_161_catalog.md](../../sources/papers/humanoid_loco_manip_161_catalog.md)
- [wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md)

## 推荐继续阅读

- [Loco-Manipulation 任务页](../tasks/loco-manipulation.md)
