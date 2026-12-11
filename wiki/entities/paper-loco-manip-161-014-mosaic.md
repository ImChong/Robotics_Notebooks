---
type: entity
tags: [paper, loco-manipulation, loco-manip-161-survey, humanoid]
status: complete
updated: 2026-12-10
venue: "curated"
summary: "MOSAIC 主要解决数据闭环：用本体状态与关节序列、遥操作/外骨骼数据、仿真交互数据采集人类操作和机器人状态，再通过扩散策略/流匹配转成可训练、可复用的全身轨迹/动作序列、低层控制器目标。关键点是把动作生成看成条件生成问题，用扩散或流匹配在多模态动作分布里采样可执行轨迹。"
original: ../../sources/papers/loco_manip_161_survey_014_mosaic.md
sources:
  - ../../sources/papers/freedof_sim2real_44_catalog.md
  - ../../sources/papers/loco_manip_161_survey_014_mosaic.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md
  - ../../sources/papers/humanoid_loco_manip_161_catalog.md
  - ../../sources/blogs/wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23.md
related:
  - ../overview/humanoid-loco-manip-161-papers-technology-map.md
  - ../overview/loco-manip-161-category-01-motion-base-wbt.md
  - ../tasks/loco-manipulation.md
  - ../overview/freedof-sim2real-44-papers-technology-map.md
---

# MOSAIC

**MOSAIC** 收录于 [具身智能研究室 · 人形 Loco-Manip 161 篇长文](https://mp.weixin.qq.com/s/pACh9EhsISiyPGdiiR0C3A) **第 014/161** 篇，归类为 **01 运控基座与通用全身跟踪**。

## 一句话定义

MOSAIC 主要解决数据闭环：用本体状态与关节序列、遥操作/外骨骼数据、仿真交互数据采集人类操作和机器人状态，再通过扩散策略/流匹配转成可训练、可复用的全身轨迹/动作序列、低层控制器目标。关键点是把动作生成看成条件生成问题，用扩散或流匹配在多模态动作分布里采样可执行轨迹。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Loco-Manip | Loco-Manipulation | 行走与操作动力学耦合的全身任务 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制层 |
| VLA | Vision-Language-Action | 视觉-语言-动作多模态策略 |

## 为什么重要

- MOSAIC 主要解决数据闭环：用本体状态与关节序列、遥操作/外骨骼数据、仿真交互数据采集人类操作和机器人状态，再通过扩散策略/流匹配转成可训练、可复用的全身轨迹/动作序列、低层控制器目标。关键点是把动作生成看成条件生成问题，用扩散或流匹配在多模态动作分布里采样可执行轨迹。
- 人形 Loco-Manip 161 篇 **#014/161** · 运控基座与通用全身跟踪。

## 核心机制（归纳）

### 策展导读要点

MOSAIC 主要解决数据闭环：用本体状态与关节序列、遥操作/外骨骼数据、仿真交互数据采集人类操作和机器人状态，再通过扩散策略/流匹配转成可训练、可复用的全身轨迹/动作序列、低层控制器目标。关键点是把动作生成看成条件生成问题，用扩散或流匹配在多模态动作分布里采样可执行轨迹。

### 方法流程图

```mermaid
flowchart LR
    In["本体状态/遥操作与外骨骼/仿真交互数据"] --> Gen["扩散策略与流匹配 (多模态分布条件采样)"]
    Gen --> Out["可复用全身轨迹/动作序列与低层控制器目标"]
    Out --> Adapt["快速残差适应与闭环数据回流"]
    Adapt --> In
```

## 工程实践

### 源码运行时序图

官方仓库 `BAAI-Humanoid/MOSAIC` 提供仿真训练与策略运行入口 `run/evaluate.sh`、`run/train_estimator.sh` 与模块 `source/rsl_rl/rsl_rl/runners/on_policy_runner.py`（检出类/函数 `OnPolicyRunner, MyOnPolicyRunner, MotionOnPolicyRunner`）。

```mermaid
sequenceDiagram
    autonumber
    participant CLI as run/evaluate.sh
    participant ENV as run/train_estimator.sh
    participant POL as source/rsl_rl/rsl_rl/runners/on_policy_runner.py
    participant SIM as torch
    CLI->>ENV: Parse args & initialize environment via run
    ENV->>SIM: Step physics & sample observations/rewards
    SIM-->>POL: Feed proprioception / visual observation tensor
    POL->>ENV: Compute action via OnPolicyRunner and log rollout/checkpoint
```

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 014/161 |
| 分组 | 01 运控基座与通用全身跟踪 |
| 原文题目 | MOSAIC: Bridging the Sim-to-Real Gap in Generalist Humanoid Motion Tracking and Teleoperation with Rapid Residual Adaptation |
| 机构 | Technical University of Munich, Munich, Germany、Tsinghua University, Beijing, China、Nanjing University, Suzhou, China、IO-AI.TECH, Shenzhen, China |
| 发表日期 | 2026年2月11日 |
| 论文/项目 | https://baai-humanoid.github.io/MOSAIC/ |

## 评测与指标

- 本条目为 161 篇清单索引条目，**未搬运原文量化 benchmark 与实机指标**；评测口径与具体数值以原文 PDF / 项目页为准。
- 评测原始出处：[原文 / 项目页](https://baai-humanoid.github.io/MOSAIC/)（见上方「核心信息」表「论文/项目」一行）。
- 横向评测对照请回到 [分类 hub](../overview/loco-manip-161-category-01-motion-base-wbt.md) 与 [技术地图](../overview/humanoid-loco-manip-161-papers-technology-map.md)。

## 结论

**MOSAIC 在 161 篇里落在「运控基座与通用全身跟踪」：原文题目指向 sim-to-real 差距与快速残差适应，而策展视角把它读成一条从多源采集到条件生成动作的数据闭环。**

- 策展口径的机制主线是：本体状态与关节序列、遥操作/外骨骼数据、仿真交互数据 → 扩散策略或流匹配 → 可复用全身轨迹与低层控制器目标，即把动作生成当作在多模态分布中采样可执行轨迹的条件生成问题。
- 两层叙述存在落差：题名强调 generalist motion tracking / teleoperation 与 rapid residual adaptation，本页摘要偏采集与生成侧；引用机制细节前应以原文 PDF / [项目页](https://baai-humanoid.github.io/MOSAIC/) 为准。
- 本条目是 **清单坐标**（014/161，TUM / 清华 / 南京大学 / IO-AI.TECH，2026-02-11），未搬运量化 benchmark 与实机指标；且单篇 loco-manip 工作不自动解决底层 WBC 鲁棒性，须与运控/接触控制对照。

## 与其他工作对比

- 与 [humanoid-loco-manip-161-papers-technology-map](../overview/humanoid-loco-manip-161-papers-technology-map.md)、[loco-manip-161-category-01-motion-base-wbt](../overview/loco-manip-161-category-01-motion-base-wbt.md)、[loco-manipulation](../tasks/loco-manipulation.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 常见误区与局限

1. 161 篇策展条目提供 **地图坐标**；量化 benchmark 与实机指标以原文 PDF / 项目页为准。
2. Loco-manip 单篇工作不自动解决 **底层 WBC 鲁棒性**；须与运控/接触控制对照。

## 关联页面

- [扩散策略](../methods/diffusion-policy.md) — 延伸阅读，了解条件动作生成。

## 关联页面

- 技术地图：[humanoid-loco-manip-161-papers-technology-map.md](../overview/humanoid-loco-manip-161-papers-technology-map.md)
- 分类 hub：[loco-manip-161-category-01-motion-base-wbt.md](../overview/loco-manip-161-category-01-motion-base-wbt.md)
- 原始 source：[loco_manip_161_survey_014_mosaic.md](../../sources/papers/loco_manip_161_survey_014_mosaic.md)

## 参考来源

- [loco_manip_161_survey_014_mosaic.md](../../sources/papers/loco_manip_161_survey_014_mosaic.md) — 161 篇策展摘录
- [humanoid_loco_manip_161_catalog.md](../../sources/papers/humanoid_loco_manip_161_catalog.md)
- [wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md)
- [freedof_sim2real_44_catalog](../../sources/papers/freedof_sim2real_44_catalog.md)
- [wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23](../../sources/blogs/wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23.md)

## 推荐继续阅读

- [Loco-Manipulation 任务页](../tasks/loco-manipulation.md)
