---
type: entity
tags: [paper, loco-manipulation, loco-manip-161-survey, humanoid]
status: complete
updated: 2026-12-10
venue: "curated"
summary: "Gallant 先从相机图像/多视角观测、本体状态与关节序列、深度/点云/高度图恢复场景、目标或运动表征，再用策略网络和控制模块生成地形/场景表征、导航/到达目标。关键点是把策略网络和控制模块放在同一条训练/部署链路里，减少高层目标到低层动作之间的断点。"
original: ../../sources/papers/loco_manip_161_survey_137_gallant.md
sources:
  - ../../sources/papers/loco_manip_161_survey_137_gallant.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md
  - ../../sources/papers/humanoid_loco_manip_161_catalog.md
related:
  - ../overview/humanoid-loco-manip-161-papers-technology-map.md
  - ../overview/loco-manip-161-category-08-hardware-deployment.md
  - ../tasks/loco-manipulation.md
---

# Gallant

**Gallant** 收录于 [具身智能研究室 · 人形 Loco-Manip 161 篇长文](https://mp.weixin.qq.com/s/pACh9EhsISiyPGdiiR0C3A) **第 137/161** 篇，归类为 **08 硬件平台、感知配置与部署扩展**。

## 一句话定义

Gallant 先从相机图像/多视角观测、本体状态与关节序列、深度/点云/高度图恢复场景、目标或运动表征，再用策略网络和控制模块生成地形/场景表征、导航/到达目标。关键点是把策略网络和控制模块放在同一条训练/部署链路里，减少高层目标到低层动作之间的断点。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Loco-Manip | Loco-Manipulation | 行走与操作动力学耦合的全身任务 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制层 |
| VLA | Vision-Language-Action | 视觉-语言-动作多模态策略 |

## 为什么重要

- Gallant 先从相机图像/多视角观测、本体状态与关节序列、深度/点云/高度图恢复场景、目标或运动表征，再用策略网络和控制模块生成地形/场景表征、导航/到达目标。关键点是把策略网络和控制模块放在同一条训练/部署链路里，减少高层目标到低层动作之间的断点。
- 人形 Loco-Manip 161 篇 **#137/161** · 硬件平台、感知配置与部署扩展。

## 核心机制（归纳）

### 策展导读要点

Gallant 先从相机图像/多视角观测、本体状态与关节序列、深度/点云/高度图恢复场景、目标或运动表征，再用策略网络和控制模块生成地形/场景表征、导航/到达目标。关键点是把策略网络和控制模块放在同一条训练/部署链路里，减少高层目标到低层动作之间的断点。

### 方法流程图

```mermaid
flowchart LR
    In["相机图像与多视角 / 本体状态与关节 / 深度点云高度图"] --> Voxel["体素与高度图 3D 地形、场景与目标表征"]
    Voxel --> Chain["统一训练与部署链路: 策略网络 -> 控制模块"]
    Chain --> Out["地形与场景表征 / 3D 受限地形导航与到达目标"]
```

## 工程实践

### 源码运行时序图

官方仓库 `InternRobotics/Gallant` 提供仿真训练与策略运行入口 `src/gallant/env.py`、`scripts/vis_terrain.py` 与模块 `src/gallant/reward.py`（检出类/函数 `HussarPillarCfg, torques_scaled, feet_stumble`）。

```mermaid
sequenceDiagram
    autonumber
    participant CLI as src/gallant/env.py
    participant ENV as scripts/vis_terrain.py
    participant POL as src/gallant/reward.py
    participant SIM as active_adaptation
    CLI->>ENV: Parse args & initialize environment via main
    ENV->>SIM: Step physics & sample observations/rewards
    SIM-->>POL: Feed proprioception / visual observation tensor
    POL->>ENV: Compute action via HussarPillarCfg and log rollout/checkpoint
```

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 137/161 |
| 分组 | 08 硬件平台、感知配置与部署扩展 |
| 原文题目 | Gallant: Voxel Grid-based Humanoid Locomotion and Local-navigation across 3D Constrained Terrains |
| 机构 | Shanghai Artificial Intelligence Laboratory、The Chinese University of Hong Kong、University of Science and Technology of China、University of Tokyo |
| 发表日期 | 2025年11月18日 |
| 论文/项目 | https://gallantloco.github.io/ |

## 评测与指标

- 本条目为 161 篇清单索引条目，**未搬运原文量化 benchmark 与实机指标**；评测口径与具体数值以原文 PDF / 项目页为准。
- 评测原始出处：[原文 / 项目页](https://gallantloco.github.io/)（见上方「核心信息」表「论文/项目」一行）。
- 横向评测对照请回到 [分类 hub](../overview/loco-manip-161-category-08-hardware-deployment.md) 与 [技术地图](../overview/humanoid-loco-manip-161-papers-technology-map.md)。

## 结论

**Gallant 的落点是「感知—局部导航—运控不分家」：把体素/高度图一类的三维地形表征与策略网络、控制模块放进同一条训练与部署链路，减少高层目标到低层动作之间的断点。**

- 起作用的机制链是：相机图像/多视角观测、本体状态与关节序列、深度/点云/高度图先恢复地形/场景表征，再由策略网络与控制模块直接产出导航/到达目标。
- 适用边界由题目本身限定——3D 受限地形上的人形行走与局部导航，归 **08 硬件平台、感知配置与部署扩展**，不覆盖操作任务，也不自动解决底层 WBC 鲁棒性。
- 本页没有搬运原文量化 benchmark 与实机指标，数值以 [原文 / 项目页](https://gallantloco.github.io/) 为准。

## 与其他工作对比

- 与 [humanoid-loco-manip-161-papers-technology-map](../overview/humanoid-loco-manip-161-papers-technology-map.md)、[loco-manip-161-category-08-hardware-deployment](../overview/loco-manip-161-category-08-hardware-deployment.md)、[loco-manipulation](../tasks/loco-manipulation.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 常见误区与局限

1. 161 篇策展条目提供 **地图坐标**；量化 benchmark 与实机指标以原文 PDF / 项目页为准。
2. Loco-manip 单篇工作不自动解决 **底层 WBC 鲁棒性**；须与运控/接触控制对照。

## 关联页面

- 技术地图：[humanoid-loco-manip-161-papers-technology-map.md](../overview/humanoid-loco-manip-161-papers-technology-map.md)
- 分类 hub：[loco-manip-161-category-08-hardware-deployment.md](../overview/loco-manip-161-category-08-hardware-deployment.md)
- 原始 source：[loco_manip_161_survey_137_gallant.md](../../sources/papers/loco_manip_161_survey_137_gallant.md)

## 关联页面

- [视觉表征学习](../methods/visual-representation-learning.md)：对照图像特征与下游视觉任务。

## 参考来源

- [loco_manip_161_survey_137_gallant.md](../../sources/papers/loco_manip_161_survey_137_gallant.md) — 161 篇策展摘录
- [humanoid_loco_manip_161_catalog.md](../../sources/papers/humanoid_loco_manip_161_catalog.md)
- [wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md)

## 推荐继续阅读

- [机器人论文阅读笔记：Gallant](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/08_Navigation/Gallant__Voxel_Grid-based_Humanoid_Locomotion_and_Local-navigation_across_3D_Constrained_Terrains/Gallant__Voxel_Grid-based_Humanoid_Locomotion_and_Local-navigation_across_3D_Constrained_Terrains.html)
- [Loco-Manipulation 任务页](../tasks/loco-manipulation.md)
- 同题深读/既有实体：[paper-loco-manip-161-137-gallant](../entities/paper-loco-manip-161-137-gallant.md)
