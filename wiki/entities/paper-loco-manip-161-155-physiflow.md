---
type: entity
tags: [paper, loco-manipulation, loco-manip-161-survey, humanoid]
status: complete
updated: 2026-12-10
venue: "curated"
summary: "PhysiFlow 的实现路径是先把语言指令、相机图像/多视角观测、本体状态与关节序列编码成多模态表征，再用扩散策略/流匹配、VLA 多模态动作模型、VLM 语义规划/路由预测全身轨迹/动作序列、动作 chunk/token。关键点是保留 VLM 的语义理解，同时增加机器人状态和动作头，避免只停留在语言规划。"
original: ../../sources/papers/loco_manip_161_survey_155_physiflow.md
sources:
  - ../../sources/papers/loco_manip_161_survey_155_physiflow.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md
  - ../../sources/papers/humanoid_loco_manip_161_catalog.md
related:
  - ../overview/humanoid-loco-manip-161-papers-technology-map.md
  - ../overview/loco-manip-161-category-09-vla-world-models.md
  - ../tasks/loco-manipulation.md
---

# PhysiFlow

**PhysiFlow** 收录于 [具身智能研究室 · 人形 Loco-Manip 161 篇长文](https://mp.weixin.qq.com/s/pACh9EhsISiyPGdiiR0C3A) **第 155/161** 篇，归类为 **09 人形 VLA、世界模型与通用操作**。

## 一句话定义

PhysiFlow 的实现路径是先把语言指令、相机图像/多视角观测、本体状态与关节序列编码成多模态表征，再用扩散策略/流匹配、VLA 多模态动作模型、VLM 语义规划/路由预测全身轨迹/动作序列、动作 chunk/token。关键点是保留 VLM 的语义理解，同时增加机器人状态和动作头，避免只停留在语言规划。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Loco-Manip | Loco-Manipulation | 行走与操作动力学耦合的全身任务 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制层 |
| VLA | Vision-Language-Action | 视觉-语言-动作多模态策略 |

## 为什么重要

- PhysiFlow 的实现路径是先把语言指令、相机图像/多视角观测、本体状态与关节序列编码成多模态表征，再用扩散策略/流匹配、VLA 多模态动作模型、VLM 语义规划/路由预测全身轨迹/动作序列、动作 chunk/token。关键点是保留 VLM 的语义理解，同时增加机器人状态和动作头，避免只停留在语言规划。
- 人形 Loco-Manip 161 篇 **#155/161** · 人形 VLA、世界模型与通用操作。

## 核心机制（归纳）

### 策展导读要点

PhysiFlow 的实现路径是先把语言指令、相机图像/多视角观测、本体状态与关节序列编码成多模态表征，再用扩散策略/流匹配、VLA 多模态动作模型、VLM 语义规划/路由预测全身轨迹/动作序列、动作 chunk/token。关键点是保留 VLM 的语义理解，同时增加机器人状态和动作头，避免只停留在语言规划。

### 方法流程图

```mermaid
flowchart LR
    In["语言指令 / 相机图像与多视角 / 本体状态与关节"] --> Enc["多模态表征编码"]
    Enc --> Brain["VLM 语义规划与路由"]
    Brain --> Flow["VLA 多模态动作模型 + 潜空间流匹配 (扩散/流匹配)"]
    Flow --> Track["鲁棒跟踪层执行"]
    Track --> Out["全身轨迹与动作序列 / 动作 chunk 与 token"]
```

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 155/161 |
| 分组 | 09 人形 VLA、世界模型与通用操作 |
| 原文题目 | PhysiFlow: Physics-Aware Humanoid Whole-Body VLA via Multi-Brain Latent Flow Matching and Robust Tracking |
| 机构 | （见原文） |
| 发表日期 | 2026年3月5日 |
| 论文/项目 | （见原文） |

## 评测与指标

- 本条目为 161 篇清单索引条目，**未搬运原文量化 benchmark 与实机指标**；评测口径与具体数值以原文 PDF / 项目页为准。
- 评测原始出处：原文 / 项目页（见综述原文）（见上方「核心信息」表「论文/项目」一行）。
- 横向评测对照请回到 [分类 hub](../overview/loco-manip-161-category-09-vla-world-models.md) 与 [技术地图](../overview/humanoid-loco-manip-161-papers-technology-map.md)。

## 结论

**PhysiFlow 针对的是 VLA 落到人形全身时的老问题——语义看得懂但动作不可执行：保留 VLM 语义的同时补上机器人状态与动作头，用 latent flow matching 生成，再交给鲁棒跟踪层执行。**

- 关键取舍是「多脑分工」：VLM 负责语义规划与路由，扩散/流匹配负责在潜空间产出全身轨迹与动作 chunk/token，跟踪层负责物理可执行，从而避免只停在语言规划。
- 归入 09 类（[人形 VLA、世界模型与通用操作](../overview/loco-manip-161-category-09-vla-world-models.md)），价值主张在全身而非桌面臂操作。
- 边界最需注意：本页为清单索引条目，机构与项目页字段均为「见原文」，physics-aware 与 robust tracking 的具体口径必须回原文核对。

## 与其他工作对比

- 与 [humanoid-loco-manip-161-papers-technology-map](../overview/humanoid-loco-manip-161-papers-technology-map.md)、[loco-manip-161-category-09-vla-world-models](../overview/loco-manip-161-category-09-vla-world-models.md)、[loco-manipulation](../tasks/loco-manipulation.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 常见误区与局限

1. 161 篇策展条目提供 **地图坐标**；量化 benchmark 与实机指标以原文 PDF / 项目页为准。
2. Loco-manip 单篇工作不自动解决 **底层 WBC 鲁棒性**；须与运控/接触控制对照。

## 关联页面

- [扩散策略](../methods/diffusion-policy.md) — 延伸阅读，了解条件动作生成。

## 关联页面

- 技术地图：[humanoid-loco-manip-161-papers-technology-map.md](../overview/humanoid-loco-manip-161-papers-technology-map.md)
- 分类 hub：[loco-manip-161-category-09-vla-world-models.md](../overview/loco-manip-161-category-09-vla-world-models.md)
- 原始 source：[loco_manip_161_survey_155_physiflow.md](../../sources/papers/loco_manip_161_survey_155_physiflow.md)

## 参考来源

- [loco_manip_161_survey_155_physiflow.md](../../sources/papers/loco_manip_161_survey_155_physiflow.md) — 161 篇策展摘录
- [humanoid_loco_manip_161_catalog.md](../../sources/papers/humanoid_loco_manip_161_catalog.md)
- [wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md)

## 推荐继续阅读

- [Loco-Manipulation 任务页](../tasks/loco-manipulation.md)
