---
type: entity
tags: [paper, loco-manipulation, loco-manip-161-survey, humanoid]
status: complete
updated: 2026-12-10
venue: "curated"
summary: "这篇工作先从人类视频/动捕轨迹恢复场景、目标或运动表征，再用扩散策略/流匹配生成全身轨迹/动作序列。关键点是把动作生成看成条件生成问题，用扩散或流匹配在多模态动作分布里采样可执行轨迹。"
original: ../../sources/papers/loco_manip_161_survey_108_n108.md
sources:
  - ../../sources/papers/loco_manip_161_survey_108_n108.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md
  - ../../sources/papers/humanoid_loco_manip_161_catalog.md
related:
  - ../overview/humanoid-loco-manip-161-papers-technology-map.md
  - ../overview/loco-manip-161-category-04-generative-language-trajectory.md
  - ../tasks/loco-manipulation.md
---

# 揭示数据和模型扩展对人形机器人高级控制的影响

**揭示数据和模型扩展对人形机器人高级控制的影响** 收录于 [具身智能研究室 · 人形 Loco-Manip 161 篇长文](https://mp.weixin.qq.com/s/pACh9EhsISiyPGdiiR0C3A) **第 108/161** 篇，归类为 **04 生成式运动、语言控制与轨迹规划**。

## 一句话定义

这篇工作先从人类视频/动捕轨迹恢复场景、目标或运动表征，再用扩散策略/流匹配生成全身轨迹/动作序列。关键点是把动作生成看成条件生成问题，用扩散或流匹配在多模态动作分布里采样可执行轨迹。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Loco-Manip | Loco-Manipulation | 行走与操作动力学耦合的全身任务 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制层 |
| VLA | Vision-Language-Action | 视觉-语言-动作多模态策略 |

## 为什么重要

- 这篇工作先从人类视频/动捕轨迹恢复场景、目标或运动表征，再用扩散策略/流匹配生成全身轨迹/动作序列。关键点是把动作生成看成条件生成问题，用扩散或流匹配在多模态动作分布里采样可执行轨迹。
- 人形 Loco-Manip 161 篇 **#108/161** · 生成式运动、语言控制与轨迹规划。

## 核心机制（归纳）

### 策展导读要点

这篇工作先从人类视频/动捕轨迹恢复场景、目标或运动表征，再用扩散策略/流匹配生成全身轨迹/动作序列。关键点是把动作生成看成条件生成问题，用扩散或流匹配在多模态动作分布里采样可执行轨迹。

### 方法流程图

```mermaid
flowchart LR
    In["人类视频与动捕轨迹 (数据规模扩展)"] --> Repr["恢复场景、目标与运动表征"]
    Repr --> Diff["扩散策略与流匹配 (模型规模扩展)"]
    Diff --> Out["人形高层控制全身轨迹与动作序列"]
```

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 108/161 |
| 分组 | 04 生成式运动、语言控制与轨迹规划 |
| 原文题目 | Unveiling the Impact of Data and Model Scaling on High-Level Control for Humanoid Robots |
| 机构 | Shanghai Jiao Tong University、Shanghai AI Laboratory、Zhejiang University、University of Michigan |
| 发表日期 | 2025年12月7日 |
| 论文/项目 | https://vfishc.github.io/schur/ |

## 评测与指标

- 本条目为 161 篇清单索引条目，**未搬运原文量化 benchmark 与实机指标**；评测口径与具体数值以原文 PDF / 项目页为准。
- 评测原始出处：[原文 / 项目页](https://vfishc.github.io/schur/)（见上方「核心信息」表「论文/项目」一行）。
- 横向评测对照请回到 [分类 hub](../overview/loco-manip-161-category-04-generative-language-trajectory.md) 与 [技术地图](../overview/humanoid-loco-manip-161-papers-technology-map.md)。

## 结论

**这篇的被测对象不是某个新控制器，而是「数据规模与模型规模」本身——它要回答扩到多大才对人形高层控制真正有用。**

- 方法链路刻意保持简单：人类视频/动捕轨迹 → 场景/目标/运动表征 → 扩散策略/流匹配生成全身轨迹，链路越干净，规模才越接近唯一变量。
- 作用层是 high-level control，不承诺底层 WBC 鲁棒性，须与运控/接触控制条目对照阅读。
- 这类工作的价值全在曲线与拐点上，而本页作为清单索引条目未搬运任何量化结果——结论必须回到 [原文 / 项目页](https://vfishc.github.io/schur/)。
- 在 161 篇里归入 **04 生成式运动、语言控制与轨迹规划**，可作为该分支的 scaling 参照系，横向对照见 [分类 hub](../overview/loco-manip-161-category-04-generative-language-trajectory.md)。

## 与其他工作对比

- 与 [humanoid-loco-manip-161-papers-technology-map](../overview/humanoid-loco-manip-161-papers-technology-map.md)、[loco-manip-161-category-04-generative-language-trajectory](../overview/loco-manip-161-category-04-generative-language-trajectory.md)、[loco-manipulation](../tasks/loco-manipulation.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 常见误区与局限

1. 161 篇策展条目提供 **地图坐标**；量化 benchmark 与实机指标以原文 PDF / 项目页为准。
2. Loco-manip 单篇工作不自动解决 **底层 WBC 鲁棒性**；须与运控/接触控制对照。

## 关联页面

- [扩散策略](../methods/diffusion-policy.md) — 延伸阅读，了解条件动作生成。

## 关联页面

- 技术地图：[humanoid-loco-manip-161-papers-technology-map.md](../overview/humanoid-loco-manip-161-papers-technology-map.md)
- 分类 hub：[loco-manip-161-category-04-generative-language-trajectory.md](../overview/loco-manip-161-category-04-generative-language-trajectory.md)
- 原始 source：[loco_manip_161_survey_108_n108.md](../../sources/papers/loco_manip_161_survey_108_n108.md)

## 参考来源

- [loco_manip_161_survey_108_n108.md](../../sources/papers/loco_manip_161_survey_108_n108.md) — 161 篇策展摘录
- [humanoid_loco_manip_161_catalog.md](../../sources/papers/humanoid_loco_manip_161_catalog.md)
- [wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md)

## 推荐继续阅读

- [Loco-Manipulation 任务页](../tasks/loco-manipulation.md)
