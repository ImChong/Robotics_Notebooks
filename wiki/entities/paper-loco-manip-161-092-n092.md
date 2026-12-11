---
type: entity
tags: [paper, loco-manipulation, loco-manip-161-survey, humanoid]
status: complete
updated: 2026-12-10
venue: "curated"
summary: "161 篇策展索引 #092：Humanoid Touch Dream（IROS 2026）— 量化指标与机制详见 canonical 论文实体页。"
original: ../../sources/papers/loco_manip_161_survey_092_n092.md
sources:
  - ../../sources/papers/loco_manip_161_survey_092_n092.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md
  - ../../sources/papers/humanoid_loco_manip_161_catalog.md
related:
  - ./paper-humanoid-touch-dream.md
  - ../overview/humanoid-loco-manip-161-papers-technology-map.md
  - ../overview/loco-manip-161-category-03-visuomotor.md
  - ../tasks/loco-manipulation.md
---

# 通过触摸梦学习多样化人形操作

**通过触摸梦学习多样化人形操作**（*Learning Versatile Humanoid Manipulation with Touch Dreaming*）收录于 [具身智能研究室 · 人形 Loco-Manip 161 篇长文](https://mp.weixin.qq.com/s/pACh9EhsISiyPGdiiR0C3A) **第 092/161** 篇，归类为 **03 视觉感知驱动的人形移动操作**。

> **Canonical 论文页：** 机制、实验与开源边界请以 [Humanoid Touch Dream（论文实体）](./paper-humanoid-touch-dream.md) 为准；本页仅保留 161 篇地图坐标。

## 一句话定义

HTD 用 RL 解耦 WBC 稳定全身、VR 采集含触觉的全身示范，并以 Touch Dreaming（预测未来手部力与触觉 latent）做多模态行为克隆，在五个接触丰富真机任务上显著超过 ACT 基线。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Loco-Manip | Loco-Manipulation | 行走与操作动力学耦合的全身任务 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制层 |
| VLA | Vision-Language-Action | 视觉-语言-动作多模态策略 |

## 为什么重要

- 这篇工作主要解决数据闭环：用相机图像/多视角观测、本体状态与关节序列、遥操作/外骨骼数据采集人类操作和机器人状态，再通过PPO/RL 策略训练、扩散策略/流匹配、MM-DiT/Transformer 动作头转成可训练、可复用的末端执行器/腕手目标、动作 chunk/token。关键点是把动作生成看成条件生成问题，用扩散或流匹配在多模态动作分布里采样可执行轨迹。
- 人形 Loco-Manip 161 篇 **#092/161** · 视觉感知驱动的人形移动操作。

## 核心机制（归纳）

### 策展导读要点

这篇工作主要解决数据闭环：用相机图像/多视角观测、本体状态与关节序列、遥操作/外骨骼数据采集人类操作和机器人状态，再通过PPO/RL 策略训练、扩散策略/流匹配、MM-DiT/Transformer 动作头转成可训练、可复用的末端执行器/腕手目标、动作 chunk/token。关键点是把动作生成看成条件生成问题，用扩散或流匹配在多模态动作分布里采样可执行轨迹。

### 方法流程图

```mermaid
flowchart LR
    WBC["RL 解耦 WBC 与 LBC 稳定全身"] --> VR["VR 全身采数 (含双手触觉 / 多视角图像 / 本体状态)"]
    VR --> BC["多模态 Transformer BC + Touch Dreaming (预测未来手部力与触觉 latent)"]
    BC --> Out["末端执行器与腕手目标 / 动作 chunk 与 token"]
```

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 092/161 |
| 分组 | 03 视觉感知驱动的人形移动操作 |
| 原文题目 | Learning Versatile Humanoid Manipulation with Touch Dreaming |
| 机构 | Carnegie Mellon University、UT Arlington、Bosch Center for AI、deformable objects (towel folding). B: mixed prehensile and non-prehensile manipulation for thin-profile rigid objects with limited grasp |
| 发表日期 | 2026年4月27日 |
| 论文/项目 | https://humanoid-touch-dream.github.io/ |

## 评测与指标

- 本条目为 161 篇清单索引条目，**未搬运原文量化 benchmark 与实机指标**；评测口径与具体数值以原文 PDF / 项目页为准。
- 评测原始出处：[原文 / 项目页](https://humanoid-touch-dream.github.io/)（见上方「核心信息」表「论文/项目」一行）。
- 横向评测对照请回到 [分类 hub](../overview/loco-manip-161-category-03-visuomotor.md) 与 [技术地图](../overview/humanoid-loco-manip-161-papers-technology-map.md)。

## 结论

**本条目为 161 篇策展地图坐标；完整结论、实验表与开源状态见 [paper-humanoid-touch-dream.md](./paper-humanoid-touch-dream.md)。**

- HTD 主链：解耦 WBC/LBC → VR 全身采数（含双手触觉）→ 多模态 Transformer BC + Touch Dreaming。
- 相对更强 ACT 基线平均成功率约 **+90.9% relative**；latent tactile dreaming 相对 raw tactile 约 **+30% relative**。
- WBC **已开源**（IsaacLab-Decoupled-WBC）；策略训练与 VR 采数截至 2026-09-03 **on-going**。

## 与其他工作对比

- 与 [paper-humanoid-touch-dream](./paper-humanoid-touch-dream.md)、[humanoid-loco-manip-161-papers-technology-map](../overview/humanoid-loco-manip-161-papers-technology-map.md)、[loco-manip-161-category-03-visuomotor](../overview/loco-manip-161-category-03-visuomotor.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 常见误区与局限

1. 161 篇策展条目提供 **地图坐标**；量化 benchmark 与实机指标以原文 PDF / 项目页为准。
2. Loco-manip 单篇工作不自动解决 **底层 WBC 鲁棒性**；须与运控/接触控制对照。

## 关联页面

- **Canonical：** [paper-humanoid-touch-dream.md](./paper-humanoid-touch-dream.md)
- 技术地图：[humanoid-loco-manip-161-papers-technology-map.md](../overview/humanoid-loco-manip-161-papers-technology-map.md)
- 分类 hub：[loco-manip-161-category-03-visuomotor.md](../overview/loco-manip-161-category-03-visuomotor.md)
- 原始 source：[loco_manip_161_survey_092_n092.md](../../sources/papers/loco_manip_161_survey_092_n092.md)

## 关联页面

- [行为克隆](../methods/behavior-cloning.md)：了解示范监督训练。

## 参考来源

- [loco_manip_161_survey_092_n092.md](../../sources/papers/loco_manip_161_survey_092_n092.md) — 161 篇策展摘录
- [humanoid_loco_manip_161_catalog.md](../../sources/papers/humanoid_loco_manip_161_catalog.md)
- [wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md)

## 推荐继续阅读

- [Humanoid Touch Dream（论文实体）](./paper-humanoid-touch-dream.md)
- [Loco-Manipulation 任务页](../tasks/loco-manipulation.md)
