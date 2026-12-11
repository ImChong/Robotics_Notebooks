---
type: entity
tags: [paper, loco-manipulation, loco-manip-161-survey, humanoid]
status: complete
updated: 2026-12-10
venue: "curated"
summary: "这篇工作先把语言指令、相机图像/多视角观测编码成多模态表征，再用策略网络和控制模块预测全身轨迹/动作序列。关键点是把策略网络和控制模块放在同一条训练/部署链路里，减少高层目标到低层动作之间的断点。"
original: ../../sources/papers/loco_manip_161_survey_160_n160.md
sources:
  - ../../sources/papers/loco_manip_161_survey_160_n160.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md
  - ../../sources/papers/humanoid_loco_manip_161_catalog.md
related:
  - ../overview/humanoid-loco-manip-161-papers-technology-map.md
  - ../overview/loco-manip-161-category-09-vla-world-models.md
  - ../tasks/loco-manipulation.md
---

# 通过主动空间大脑和通用动作小脑进行人形全身操作

**通过主动空间大脑和通用动作小脑进行人形全身操作** 收录于 [具身智能研究室 · 人形 Loco-Manip 161 篇长文](https://mp.weixin.qq.com/s/pACh9EhsISiyPGdiiR0C3A) **第 160/161** 篇，归类为 **09 人形 VLA、世界模型与通用操作**。

## 一句话定义

这篇工作先把语言指令、相机图像/多视角观测编码成多模态表征，再用策略网络和控制模块预测全身轨迹/动作序列。关键点是把策略网络和控制模块放在同一条训练/部署链路里，减少高层目标到低层动作之间的断点。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Loco-Manip | Loco-Manipulation | 行走与操作动力学耦合的全身任务 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制层 |
| VLA | Vision-Language-Action | 视觉-语言-动作多模态策略 |

## 为什么重要

- 这篇工作先把语言指令、相机图像/多视角观测编码成多模态表征，再用策略网络和控制模块预测全身轨迹/动作序列。关键点是把策略网络和控制模块放在同一条训练/部署链路里，减少高层目标到低层动作之间的断点。
- 人形 Loco-Manip 161 篇 **#160/161** · 人形 VLA、世界模型与通用操作。

## 核心机制（归纳）

### 策展导读要点

这篇工作先把语言指令、相机图像/多视角观测编码成多模态表征，再用策略网络和控制模块预测全身轨迹/动作序列。关键点是把策略网络和控制模块放在同一条训练/部署链路里，减少高层目标到低层动作之间的断点。

### 方法流程图

```mermaid
flowchart LR
    In["语言指令 / 相机图像与多视角观测"] --> Brain["主动空间大脑: 多模态空间表征编码"]
    Brain --> Cereb["通用动作小脑 (统一链路: 策略网络 -> 控制模块)"]
    Cereb --> Out["全身轨迹与动作序列"]
```

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 160/161 |
| 分组 | 09 人形 VLA、世界模型与通用操作 |
| 原文题目 | Humanoid Whole-Body Manipulation via Active Spatial Brain and Generalizable Action Cerebellum |
| 机构 | School of Computer Science and Engineering, Sun Yat-sen University |
| 发表日期 | 2026年5月20日 |
| 论文/项目 | https://leungchaos.github.io/Humanoid-Whole-Body-Manipulation-via-Active-Spatial-Brain-and-Generalizable-Action-Cerebellum/ |

## 评测与指标

- 本条目为 161 篇清单索引条目，**未搬运原文量化 benchmark 与实机指标**；评测口径与具体数值以原文 PDF / 项目页为准。
- 评测原始出处：[原文 / 项目页](https://leungchaos.github.io/Humanoid-Whole-Body-Manipulation-via-Active-Spatial-Brain-and-Generalizable-Action-Cerebellum/)（见上方「核心信息」表「论文/项目」一行）。
- 横向评测对照请回到 [分类 hub](../overview/loco-manip-161-category-09-vla-world-models.md) 与 [技术地图](../overview/humanoid-loco-manip-161-papers-technology-map.md)。

## 结论

**这篇用「大脑-小脑」分工来组织人形全身操作：空间大脑负责把语言与视觉组织成空间表征，动作小脑负责把目标变成可执行全身动作，二者在同一条训练/部署链路上。**

- 真正的主张是减少断点：策略网络与控制模块不分家，高层目标到低层动作之间不再靠人工接口拼接。
- 命名点出两条卖点——空间侧强调「主动」，动作侧强调「可泛化」；本页只给到这一层，实现细节需回原文。
- 边界：输入侧本页只列了语言指令与图像/多视角观测；量化 benchmark 与实机指标以 [项目页](https://leungchaos.github.io/Humanoid-Whole-Body-Manipulation-via-Active-Spatial-Brain-and-Generalizable-Action-Cerebellum/) 为准。

## 与其他工作对比

- 与 [humanoid-loco-manip-161-papers-technology-map](../overview/humanoid-loco-manip-161-papers-technology-map.md)、[loco-manip-161-category-09-vla-world-models](../overview/loco-manip-161-category-09-vla-world-models.md)、[loco-manipulation](../tasks/loco-manipulation.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 常见误区与局限

1. 161 篇策展条目提供 **地图坐标**；量化 benchmark 与实机指标以原文 PDF / 项目页为准。
2. Loco-manip 单篇工作不自动解决 **底层 WBC 鲁棒性**；须与运控/接触控制对照。

## 关联页面

- 技术地图：[humanoid-loco-manip-161-papers-technology-map.md](../overview/humanoid-loco-manip-161-papers-technology-map.md)
- 分类 hub：[loco-manip-161-category-09-vla-world-models.md](../overview/loco-manip-161-category-09-vla-world-models.md)
- 原始 source：[loco_manip_161_survey_160_n160.md](../../sources/papers/loco_manip_161_survey_160_n160.md)

## 关联页面

- [视觉表征学习](../methods/visual-representation-learning.md)：对照图像特征与下游视觉任务。

## 参考来源

- [loco_manip_161_survey_160_n160.md](../../sources/papers/loco_manip_161_survey_160_n160.md) — 161 篇策展摘录
- [humanoid_loco_manip_161_catalog.md](../../sources/papers/humanoid_loco_manip_161_catalog.md)
- [wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md)

## 推荐继续阅读

- [Loco-Manipulation 任务页](../tasks/loco-manipulation.md)
