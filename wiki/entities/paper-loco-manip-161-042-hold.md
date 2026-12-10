---
type: entity
tags: [paper, loco-manipulation, loco-manip-161-survey, humanoid]
status: complete
updated: 2026-12-10
venue: "curated"
summary: "Hold 先从相机图像/多视角观测恢复场景、目标或运动表征，再用ACT/行为克隆模仿学习生成全身轨迹/动作序列、末端执行器/腕手目标、低层控制器目标。关键点是把示范轨迹压成可监督的动作预测问题，再通过动作 chunk 或闭环执行降低时序抖动。"
original: ../../sources/papers/loco_manip_161_survey_042_hold.md
sources:
  - ../../sources/papers/loco_manip_161_survey_042_hold.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md
  - ../../sources/papers/humanoid_loco_manip_161_catalog.md
related:
  - ../overview/humanoid-loco-manip-161-papers-technology-map.md
  - ../overview/loco-manip-161-category-02-upper-body-interface.md
  - ../tasks/loco-manipulation.md
---

# Hold

**Hold** 收录于 [具身智能研究室 · 人形 Loco-Manip 161 篇长文](https://mp.weixin.qq.com/s/pACh9EhsISiyPGdiiR0C3A) **第 042/161** 篇，归类为 **02 上半身中心控制与移动操作接口**。

## 一句话定义

Hold 先从相机图像/多视角观测恢复场景、目标或运动表征，再用ACT/行为克隆模仿学习生成全身轨迹/动作序列、末端执行器/腕手目标、低层控制器目标。关键点是把示范轨迹压成可监督的动作预测问题，再通过动作 chunk 或闭环执行降低时序抖动。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Loco-Manip | Loco-Manipulation | 行走与操作动力学耦合的全身任务 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制层 |
| VLA | Vision-Language-Action | 视觉-语言-动作多模态策略 |

## 为什么重要

- Hold 先从相机图像/多视角观测恢复场景、目标或运动表征，再用ACT/行为克隆模仿学习生成全身轨迹/动作序列、末端执行器/腕手目标、低层控制器目标。关键点是把示范轨迹压成可监督的动作预测问题，再通过动作 chunk 或闭环执行降低时序抖动。
- 人形 Loco-Manip 161 篇 **#042/161** · 上半身中心控制与移动操作接口。

## 核心机制（归纳）

### 策展导读要点

Hold 先从相机图像/多视角观测恢复场景、目标或运动表征，再用ACT/行为克隆模仿学习生成全身轨迹/动作序列、末端执行器/腕手目标、低层控制器目标。关键点是把示范轨迹压成可监督的动作预测问题，再通过动作 chunk 或闭环执行降低时序抖动。

### 方法流程图

```mermaid
flowchart LR
    Img["相机图像与多视角观测"] --> Rep["恢复场景/目标/运动表征"]
    Rep --> BC["ACT/行为克隆 (可监督动作预测)"]
    BC --> Chunk["动作 Chunk 与闭环执行 (降低时序抖动)"]
    Chunk --> Out["全身轨迹/末端稳定目标/低层控制器目标"]
```

## 工程实践

### 源码运行时序图

官方仓库 `LeCAR-Lab/SoFTA` 提供仿真训练与策略运行入口 `humanoidverse/eval_agent.py`、`humanoidverse/train_agent.py` 与模块 `humanoidverse/utils/inference_helpers.py`（检出类/函数 `PPO, main, export_policy_as_jit`）。

```mermaid
sequenceDiagram
    autonumber
    participant CLI as humanoidverse/eval_agent.py
    participant ENV as humanoidverse/train_agent.py
    participant POL as humanoidverse/utils/inference_helpers.py
    participant SIM as hydra
    CLI->>ENV: Parse args & initialize environment via main
    ENV->>SIM: Step physics & sample observations/rewards
    SIM-->>POL: Feed proprioception / visual observation tensor
    POL->>ENV: Compute action via PPO and log rollout/checkpoint
```

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 042/161 |
| 分组 | 02 上半身中心控制与移动操作接口 |
| 原文题目 | Hold My Beer: Learning Gentle Humanoid Locomotion and End-Effector Stabilization Control |
| 机构 | Carnegie Mellon University |
| 发表日期 | 2025年6月3日 |
| 论文/项目 | https://lecar-lab.github.io/SoFTA/ |

## 评测与指标

- 本条目为 161 篇清单索引条目，**未搬运原文量化 benchmark 与实机指标**；评测口径与具体数值以原文 PDF / 项目页为准。
- 评测原始出处：[原文 / 项目页](https://lecar-lab.github.io/SoFTA/)（见上方「核心信息」表「论文/项目」一行）。
- 横向评测对照请回到 [分类 hub](../overview/loco-manip-161-category-02-upper-body-interface.md) 与 [技术地图](../overview/humanoid-loco-manip-161-papers-technology-map.md)。

## 结论

**Hold（Hold My Beer / SoFTA，CMU）针对的是「走起来手还得稳」：把 gentle locomotion 与末端执行器稳定当成同一个控制问题，而策展摘要把它读成一条从视觉观测到模仿学习动作预测的链路。**

- 策展口径的机制主线：从相机图像/多视角观测恢复场景、目标或运动表征 → ACT/行为克隆 → 全身轨迹、末端执行器/腕手目标与低层控制器目标；动作 chunk 或闭环执行用于压时序抖动。
- 两层叙述有落差：题名落在 locomotion 与 end-effector stabilization **控制**，本页摘要落在示范监督下的动作预测；机制细节以原文 PDF / [项目页](https://lecar-lab.github.io/SoFTA/) 为准。
- 本条目为 **清单坐标**（042/161 · 02 上半身中心控制与移动操作接口，CMU，2025-06-03），未搬运量化指标；末端稳定这类任务尤其依赖底层运控，须与运控/接触控制页对照，不能默认单篇工作已解决 WBC 鲁棒性。

## 与其他工作对比

- 与 [humanoid-loco-manip-161-papers-technology-map](../overview/humanoid-loco-manip-161-papers-technology-map.md)、[loco-manip-161-category-02-upper-body-interface](../overview/loco-manip-161-category-02-upper-body-interface.md)、[loco-manipulation](../tasks/loco-manipulation.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 常见误区与局限

1. 161 篇策展条目提供 **地图坐标**；量化 benchmark 与实机指标以原文 PDF / 项目页为准。
2. Loco-manip 单篇工作不自动解决 **底层 WBC 鲁棒性**；须与运控/接触控制对照。

## 关联页面

- [模仿学习](../methods/imitation-learning.md) — 延伸阅读，了解从示范或参考动作学习。

## 关联页面

- 技术地图：[humanoid-loco-manip-161-papers-technology-map.md](../overview/humanoid-loco-manip-161-papers-technology-map.md)
- 分类 hub：[loco-manip-161-category-02-upper-body-interface.md](../overview/loco-manip-161-category-02-upper-body-interface.md)
- 原始 source：[loco_manip_161_survey_042_hold.md](../../sources/papers/loco_manip_161_survey_042_hold.md)

## 参考来源

- [loco_manip_161_survey_042_hold.md](../../sources/papers/loco_manip_161_survey_042_hold.md) — 161 篇策展摘录
- [humanoid_loco_manip_161_catalog.md](../../sources/papers/humanoid_loco_manip_161_catalog.md)
- [wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md)

## 推荐继续阅读

- [Loco-Manipulation 任务页](../tasks/loco-manipulation.md)
