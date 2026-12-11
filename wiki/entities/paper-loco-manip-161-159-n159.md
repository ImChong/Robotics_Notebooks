---
type: entity
tags: [paper, loco-manipulation, loco-manip-161-survey, humanoid]
status: complete
updated: 2026-12-10
venue: "curated"
summary: "这篇工作先把语言指令、相机图像/多视角观测、本体状态与关节序列编码成多模态表征，再用ACT/行为克隆模仿学习、扩散策略/流匹配、VLA 多模态动作模型预测动作 chunk/token。关键点是让视频/世界模型提供可预测的物理先验，再由动作头把语义目标变成连续控制。"
original: ../../sources/papers/loco_manip_161_survey_159_n159.md
sources:
  - ../../sources/papers/loco_manip_161_survey_159_n159.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md
  - ../../sources/papers/humanoid_loco_manip_161_catalog.md
related:
  - ../overview/humanoid-loco-manip-161-papers-technology-map.md
  - ../overview/loco-manip-161-category-09-vla-world-models.md
  - ../tasks/loco-manipulation.md
---

# 世界行动模型是零样本策略

**世界行动模型是零样本策略** 收录于 [具身智能研究室 · 人形 Loco-Manip 161 篇长文](https://mp.weixin.qq.com/s/pACh9EhsISiyPGdiiR0C3A) **第 159/161** 篇，归类为 **09 人形 VLA、世界模型与通用操作**。

## 一句话定义

这篇工作先把语言指令、相机图像/多视角观测、本体状态与关节序列编码成多模态表征，再用ACT/行为克隆模仿学习、扩散策略/流匹配、VLA 多模态动作模型预测动作 chunk/token。关键点是让视频/世界模型提供可预测的物理先验，再由动作头把语义目标变成连续控制。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Loco-Manip | Loco-Manipulation | 行走与操作动力学耦合的全身任务 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制层 |
| VLA | Vision-Language-Action | 视觉-语言-动作多模态策略 |

## 为什么重要

- 这篇工作先把语言指令、相机图像/多视角观测、本体状态与关节序列编码成多模态表征，再用ACT/行为克隆模仿学习、扩散策略/流匹配、VLA 多模态动作模型预测动作 chunk/token。关键点是让视频/世界模型提供可预测的物理先验，再由动作头把语义目标变成连续控制。
- 人形 Loco-Manip 161 篇 **#159/161** · 人形 VLA、世界模型与通用操作。

## 核心机制（归纳）

### 策展导读要点

这篇工作先把语言指令、相机图像/多视角观测、本体状态与关节序列编码成多模态表征，再用ACT/行为克隆模仿学习、扩散策略/流匹配、VLA 多模态动作模型预测动作 chunk/token。关键点是让视频/世界模型提供可预测的物理先验，再由动作头把语义目标变成连续控制。

### 方法流程图

```mermaid
flowchart LR
    In["语言指令 / 相机图像与多视角 / 本体状态与关节"] --> Enc["多模态表征编码"]
    Enc --> WM["视频与世界模型 (可预测物理先验)"]
    WM --> Head["VLA 多模态动作头 (ACT/行为克隆 + 扩散策略与流匹配)"]
    Head --> Out["连续控制动作 chunk 与 token (零样本策略)"]
```

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 159/161 |
| 分组 | 09 人形 VLA、世界模型与通用操作 |
| 原文题目 | World Action Models are Zero-shot Policies |
| 机构 | NVIDIA |
| 发表日期 | 2026年2月4日 |
| 论文/项目 | https://dreamzero0.github.io |

## 评测与指标

- 本条目为 161 篇清单索引条目，**未搬运原文量化 benchmark 与实机指标**；评测口径与具体数值以原文 PDF / 项目页为准。
- 评测原始出处：[原文 / 项目页](https://dreamzero0.github.io)（见上方「核心信息」表「论文/项目」一行）。
- 横向评测对照请回到 [分类 hub](../overview/loco-manip-161-category-09-vla-world-models.md) 与 [技术地图](../overview/humanoid-loco-manip-161-papers-technology-map.md)。

## 结论

**这篇的主张很强：世界动作模型本身就是零样本策略——物理先验由视频/世界模型提供，动作头只负责把语义目标翻成连续控制，不必为每个新任务再训一个 policy。**

- 关键分工是「世界模型给可预测的物理先验 + 动作头出 chunk/token」，零样本能力压在前者的预测质量上，而不是动作头的容量。
- 输入是语言指令、相机图像/多视角观测与本体状态构成的多模态表征，吃的是 VLA 那一套数据，与依赖动捕/遥操作专用数据的路线不同。
- 「零样本」是本页转述的原文主张，本条目未搬运任何量化 benchmark，成立范围（哪些任务、哪种本体）必须回到 [原文 / 项目页](https://dreamzero0.github.io)。
- 归在 **09 人形 VLA、世界模型与通用操作**，解决的是任务层泛化；底层 WBC 鲁棒性不在其射程内，须与运控/接触控制条目对照。

## 与其他工作对比

- 与 [humanoid-loco-manip-161-papers-technology-map](../overview/humanoid-loco-manip-161-papers-technology-map.md)、[loco-manip-161-category-09-vla-world-models](../overview/loco-manip-161-category-09-vla-world-models.md)、[loco-manipulation](../tasks/loco-manipulation.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 常见误区与局限

1. 161 篇策展条目提供 **地图坐标**；量化 benchmark 与实机指标以原文 PDF / 项目页为准。
2. Loco-manip 单篇工作不自动解决 **底层 WBC 鲁棒性**；须与运控/接触控制对照。

## 关联页面

- [模仿学习](../methods/imitation-learning.md) — 延伸阅读，了解从示范或参考动作学习。

## 关联页面

- 技术地图：[humanoid-loco-manip-161-papers-technology-map.md](../overview/humanoid-loco-manip-161-papers-technology-map.md)
- 分类 hub：[loco-manip-161-category-09-vla-world-models.md](../overview/loco-manip-161-category-09-vla-world-models.md)
- 原始 source：[loco_manip_161_survey_159_n159.md](../../sources/papers/loco_manip_161_survey_159_n159.md)

## 参考来源

- [loco_manip_161_survey_159_n159.md](../../sources/papers/loco_manip_161_survey_159_n159.md) — 161 篇策展摘录
- [humanoid_loco_manip_161_catalog.md](../../sources/papers/humanoid_loco_manip_161_catalog.md)
- [wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md)

## 推荐继续阅读

- [Loco-Manipulation 任务页](../tasks/loco-manipulation.md)
