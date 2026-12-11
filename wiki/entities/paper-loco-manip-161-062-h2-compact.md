---
type: entity
tags: [paper, loco-manipulation, loco-manip-161-survey, humanoid]
status: complete
updated: 2026-12-10
venue: "curated"
summary: "H2-COMPACT 先从相机图像/多视角观测、本体状态与关节序列、仿真交互数据恢复场景、目标或运动表征，再用扩散策略/流匹配、分层技能/专家策略生成关节位置/力矩命令、全身轨迹/动作序列、地形/场景表征。关键点是把动作生成看成条件生成问题，用扩散或流匹配在多模态动作分布里采样可执行轨迹。"
original: ../../sources/papers/loco_manip_161_survey_062_h2-compact.md
sources:
  - ../../sources/papers/loco_manip_161_survey_062_h2-compact.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md
  - ../../sources/papers/humanoid_loco_manip_161_catalog.md
related:
  - ../overview/humanoid-loco-manip-161-papers-technology-map.md
  - ../overview/loco-manip-161-category-03-visuomotor.md
  - ../tasks/loco-manipulation.md
---

# H2-COMPACT

**H2-COMPACT** 收录于 [具身智能研究室 · 人形 Loco-Manip 161 篇长文](https://mp.weixin.qq.com/s/pACh9EhsISiyPGdiiR0C3A) **第 062/161** 篇，归类为 **03 视觉感知驱动的人形移动操作**。

## 一句话定义

H2-COMPACT 先从相机图像/多视角观测、本体状态与关节序列、仿真交互数据恢复场景、目标或运动表征，再用扩散策略/流匹配、分层技能/专家策略生成关节位置/力矩命令、全身轨迹/动作序列、地形/场景表征。关键点是把动作生成看成条件生成问题，用扩散或流匹配在多模态动作分布里采样可执行轨迹。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Loco-Manip | Loco-Manipulation | 行走与操作动力学耦合的全身任务 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制层 |
| VLA | Vision-Language-Action | 视觉-语言-动作多模态策略 |

## 为什么重要

- H2-COMPACT 先从相机图像/多视角观测、本体状态与关节序列、仿真交互数据恢复场景、目标或运动表征，再用扩散策略/流匹配、分层技能/专家策略生成关节位置/力矩命令、全身轨迹/动作序列、地形/场景表征。关键点是把动作生成看成条件生成问题，用扩散或流匹配在多模态动作分布里采样可执行轨迹。
- 人形 Loco-Manip 161 篇 **#062/161** · 视觉感知驱动的人形移动操作。

## 核心机制（归纳）

### 策展导读要点

H2-COMPACT 先从相机图像/多视角观测、本体状态与关节序列、仿真交互数据恢复场景、目标或运动表征，再用扩散策略/流匹配、分层技能/专家策略生成关节位置/力矩命令、全身轨迹/动作序列、地形/场景表征。关键点是把动作生成看成条件生成问题，用扩散或流匹配在多模态动作分布里采样可执行轨迹。

### 方法流程图

```mermaid
flowchart LR
    Obs["多视角观测/本体状态/仿真交互数据"] --> Rep["恢复场景/目标/运动表征"]
    Rep --> Gen["扩散策略/流匹配 + 分层技能/专家策略"]
    Gen --> Out["关节位置与力矩命令/全身轨迹/地形与场景表征"]
```

## 工程实践

### 源码运行时序图

官方仓库 `bethalageetachandraraju/h2_compact` 提供可运行节点与启动入口，主入口为 `main.py`、核心实现 `main.sh` 与 `demo.py`（检出函数/符号 `set_seed, run`）。

```mermaid
sequenceDiagram
    autonumber
    participant L as main.py
    participant N1 as main.sh
    participant N2 as demo.py
    participant OUT as main
    L->>N1: Load params and start node main
    N1->>N2: Publish sensor stream and state via set_seed
    N2->>OUT: Run online estimation / optimization and update map or control
    OUT-->>N1: Feedback refined state / visualization topic
```

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 062/161 |
| 分组 | 03 视觉感知驱动的人形移动操作 |
| 原文题目 | H2-COMPACT: Human–Humanoid Co-Manipulation via Adaptive Contact Trajectory Policies |
| 机构 | （见原文） |
| 发表日期 | 2025年5月23日 |
| 论文/项目 | https://h2compact.github.io/h2compact/ |

## 评测与指标

- 本条目为 161 篇清单索引条目，**未搬运原文量化 benchmark 与实机指标**；评测口径与具体数值以原文 PDF / 项目页为准。
- 评测原始出处：[原文 / 项目页](https://h2compact.github.io/h2compact/)（见上方「核心信息」表「论文/项目」一行）。
- 横向评测对照请回到 [分类 hub](../overview/loco-manip-161-category-03-visuomotor.md) 与 [技术地图](../overview/humanoid-loco-manip-161-papers-technology-map.md)。

## 结论

**H2-COMPACT 处理的是人与人形共同搬运时的接触轨迹自适应：它把动作生成当条件生成问题，用扩散/流匹配在多模态动作分布里采样可执行的接触轨迹，而不是回归单一轨迹。**

- 起作用的机制是扩散策略/流匹配加分层技能/专家策略，输出落在关节位置/力矩命令与全身轨迹上，同时恢复地形/场景表征。
- 链路是「感知 → 表征 → 生成」的两段式：先从相机图像/多视角观测、本体状态与仿真交互数据恢复场景、目标或运动表征，再据此生成动作，而非端到端直出。
- 适用边界：本页是 161 篇清单坐标（**#062**，03 视觉感知驱动的人形移动操作），量化 benchmark 与实机指标以原文 / 项目页为准。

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
- 同组 NYUAD 遥操作接口：[Immersive Social VR+LLM](./paper-immersive-social-vr-llm-humanoids.md)
- 原始 source：[loco_manip_161_survey_062_h2-compact.md](../../sources/papers/loco_manip_161_survey_062_h2-compact.md)

## 参考来源

- [loco_manip_161_survey_062_h2-compact.md](../../sources/papers/loco_manip_161_survey_062_h2-compact.md) — 161 篇策展摘录
- [humanoid_loco_manip_161_catalog.md](../../sources/papers/humanoid_loco_manip_161_catalog.md)
- [wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md)

## 推荐继续阅读

- [机器人论文阅读笔记：H2-COMPACT](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/04_Loco-Manipulation_and_WBC/H2-COMPACT__Human-Humanoid_Co-Manipulation_via_Adaptive_Contact_Trajectory/H2-COMPACT__Human-Humanoid_Co-Manipulation_via_Adaptive_Contact_Trajectory.html)
- [Loco-Manipulation 任务页](../tasks/loco-manipulation.md)
- 同题深读/既有实体：[paper-loco-manip-161-062-h2-compact](../entities/paper-loco-manip-161-062-h2-compact.md)
