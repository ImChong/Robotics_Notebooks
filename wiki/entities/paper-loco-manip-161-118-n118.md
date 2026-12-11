---
type: entity
tags: [paper, loco-manipulation, loco-manip-161-survey, humanoid]
status: complete
updated: 2026-12-10
venue: "curated"
summary: "这篇工作先从本体状态与关节序列、人类视频/动捕轨迹、仿真交互数据恢复场景、目标或运动表征，再用扩散策略/流匹配生成全身轨迹/动作序列。关键点是把动作生成看成条件生成问题，用扩散或流匹配在多模态动作分布里采样可执行轨迹。"
original: ../../sources/papers/loco_manip_161_survey_118_n118.md
sources:
  - ../../sources/papers/loco_manip_161_survey_118_n118.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md
  - ../../sources/papers/humanoid_loco_manip_161_catalog.md
related:
  - ../overview/humanoid-loco-manip-161-papers-technology-map.md
  - ../overview/loco-manip-161-category-05-mocap-human-video.md
  - ../tasks/loco-manipulation.md
---

# 腿式机械手全身动态投掷

**腿式机械手全身动态投掷** 收录于 [具身智能研究室 · 人形 Loco-Manip 161 篇长文](https://mp.weixin.qq.com/s/pACh9EhsISiyPGdiiR0C3A) **第 118/161** 篇，归类为 **05 动捕、人类视频与交互动作规划**。

## 一句话定义

这篇工作先从本体状态与关节序列、人类视频/动捕轨迹、仿真交互数据恢复场景、目标或运动表征，再用扩散策略/流匹配生成全身轨迹/动作序列。关键点是把动作生成看成条件生成问题，用扩散或流匹配在多模态动作分布里采样可执行轨迹。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Loco-Manip | Loco-Manipulation | 行走与操作动力学耦合的全身任务 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制层 |
| VLA | Vision-Language-Action | 视觉-语言-动作多模态策略 |

## 为什么重要

- 这篇工作先从本体状态与关节序列、人类视频/动捕轨迹、仿真交互数据恢复场景、目标或运动表征，再用扩散策略/流匹配生成全身轨迹/动作序列。关键点是把动作生成看成条件生成问题，用扩散或流匹配在多模态动作分布里采样可执行轨迹。
- 人形 Loco-Manip 161 篇 **#118/161** · 动捕、人类视频与交互动作规划。

## 核心机制（归纳）

### 策展导读要点

这篇工作先从本体状态与关节序列、人类视频/动捕轨迹、仿真交互数据恢复场景、目标或运动表征，再用扩散策略/流匹配生成全身轨迹/动作序列。关键点是把动作生成看成条件生成问题，用扩散或流匹配在多模态动作分布里采样可执行轨迹。

### 方法流程图

```mermaid
flowchart LR
    In["本体状态与关节序列 / 人类视频与动捕 / 仿真交互数据"] --> Repr["恢复场景、目标与运动表征"]
    Repr --> Diff["扩散策略与流匹配 (多模态条件采样)"]
    Diff --> Out["动态投掷全身轨迹与动作序列"]
```

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 118/161 |
| 分组 | 05 动捕、人类视频与交互动作规划 |
| 原文题目 | Whole-Body Dynamic Throwing with Legged Manipulators |
| 机构 | （见原文） |
| 发表日期 | 2025年4月1日 |
| 论文/项目 | （见原文） |

## 评测与指标

- 本条目为 161 篇清单索引条目，**未搬运原文量化 benchmark 与实机指标**；评测口径与具体数值以原文 PDF / 项目页为准。
- 评测原始出处：原文 / 项目页（见综述原文）（见上方「核心信息」表「论文/项目」一行）。
- 横向评测对照请回到 [分类 hub](../overview/loco-manip-161-category-05-mocap-human-video.md) 与 [技术地图](../overview/humanoid-loco-manip-161-papers-technology-map.md)。

## 结论

**投掷把 loco-manip 推到「释放时刻」这一端：全身动作必须在极短窗口内协同，这篇的选择是把整段全身轨迹当成条件生成的采样结果，而不是逐段拼装。**

- 机制上是条件生成：从本体状态与关节序列、人类视频/动捕轨迹与仿真交互数据出发，用扩散策略/流匹配在多模态动作分布里采样可执行轨迹。
- 归入 05 类（[动捕、人类视频与交互动作规划](../overview/loco-manip-161-category-05-mocap-human-video.md)），定位在动作规划侧，不是底层运控鲁棒性的解决方案。
- 边界：本页为清单索引条目，投掷距离、命中率等量化指标未搬运，机构与项目页字段均为「见原文」，须回原文 PDF 核对。

## 与其他工作对比

- 与 [humanoid-loco-manip-161-papers-technology-map](../overview/humanoid-loco-manip-161-papers-technology-map.md)、[loco-manip-161-category-05-mocap-human-video](../overview/loco-manip-161-category-05-mocap-human-video.md)、[loco-manipulation](../tasks/loco-manipulation.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 常见误区与局限

1. 161 篇策展条目提供 **地图坐标**；量化 benchmark 与实机指标以原文 PDF / 项目页为准。
2. Loco-manip 单篇工作不自动解决 **底层 WBC 鲁棒性**；须与运控/接触控制对照。

## 关联页面

- [扩散策略](../methods/diffusion-policy.md) — 延伸阅读，了解条件动作生成。

## 关联页面

- 技术地图：[humanoid-loco-manip-161-papers-technology-map.md](../overview/humanoid-loco-manip-161-papers-technology-map.md)
- 分类 hub：[loco-manip-161-category-05-mocap-human-video.md](../overview/loco-manip-161-category-05-mocap-human-video.md)
- 原始 source：[loco_manip_161_survey_118_n118.md](../../sources/papers/loco_manip_161_survey_118_n118.md)

## 参考来源

- [loco_manip_161_survey_118_n118.md](../../sources/papers/loco_manip_161_survey_118_n118.md) — 161 篇策展摘录
- [humanoid_loco_manip_161_catalog.md](../../sources/papers/humanoid_loco_manip_161_catalog.md)
- [wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md)

## 推荐继续阅读

- [Loco-Manipulation 任务页](../tasks/loco-manipulation.md)
