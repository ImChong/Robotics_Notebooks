---
type: entity
tags: [paper, loco-manipulation, loco-manip-161-survey, humanoid]
status: complete
updated: 2026-12-10
venue: "curated"
summary: "Robot Motion Diffusion Model 先从本体状态与关节序列、仿真交互数据、接触力/触觉信号恢复场景、目标或运动表征，再用PPO/RL 策略训练、ACT/行为克隆模仿学习、扩散策略/流匹配生成全身轨迹/动作序列。关键点是把动作生成看成条件生成问题，用扩散或流匹配在多模态动作分布里采样可执行轨迹。"
original: ../../sources/papers/loco_manip_161_survey_102_robot-motion-diffusion-model.md
sources:
  - ../../sources/papers/loco_manip_161_survey_102_robot-motion-diffusion-model.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md
  - ../../sources/papers/humanoid_loco_manip_161_catalog.md
related:
  - ../overview/humanoid-loco-manip-161-papers-technology-map.md
  - ../overview/loco-manip-161-category-04-generative-language-trajectory.md
  - ../tasks/loco-manipulation.md
---

# Robot Motion Diffusion Model

**Robot Motion Diffusion Model** 收录于 [具身智能研究室 · 人形 Loco-Manip 161 篇长文](https://mp.weixin.qq.com/s/pACh9EhsISiyPGdiiR0C3A) **第 102/161** 篇，归类为 **04 生成式运动、语言控制与轨迹规划**。

## 一句话定义

Robot Motion Diffusion Model 先从本体状态与关节序列、仿真交互数据、接触力/触觉信号恢复场景、目标或运动表征，再用PPO/RL 策略训练、ACT/行为克隆模仿学习、扩散策略/流匹配生成全身轨迹/动作序列。关键点是把动作生成看成条件生成问题，用扩散或流匹配在多模态动作分布里采样可执行轨迹。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Loco-Manip | Loco-Manipulation | 行走与操作动力学耦合的全身任务 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制层 |
| VLA | Vision-Language-Action | 视觉-语言-动作多模态策略 |

## 为什么重要

- Robot Motion Diffusion Model 先从本体状态与关节序列、仿真交互数据、接触力/触觉信号恢复场景、目标或运动表征，再用PPO/RL 策略训练、ACT/行为克隆模仿学习、扩散策略/流匹配生成全身轨迹/动作序列。关键点是把动作生成看成条件生成问题，用扩散或流匹配在多模态动作分布里采样可执行轨迹。
- 人形 Loco-Manip 161 篇 **#102/161** · 生成式运动、语言控制与轨迹规划。

## 核心机制（归纳）

### 策展导读要点

Robot Motion Diffusion Model 先从本体状态与关节序列、仿真交互数据、接触力/触觉信号恢复场景、目标或运动表征，再用PPO/RL 策略训练、ACT/行为克隆模仿学习、扩散策略/流匹配生成全身轨迹/动作序列。关键点是把动作生成看成条件生成问题，用扩散或流匹配在多模态动作分布里采样可执行轨迹。

### 方法流程图

```mermaid
flowchart LR
    In["本体状态与关节序列 / 仿真交互数据 / 接触力与触觉信号"] --> Repr["恢复场景、目标与运动表征"]
    Repr --> Diff["扩散策略与流匹配 (多模态条件采样)"]
    Diff --> Exec["PPO/RL 与 ACT/行为克隆映射至可执行范围"]
    Exec --> Out["角色机器人全身轨迹与动作序列"]
```

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 102/161 |
| 分组 | 04 生成式运动、语言控制与轨迹规划 |
| 原文题目 | Robot Motion Diffusion Model: Motion Generation for Robotic Characters |
| 机构 | （见原文） |
| 发表日期 | （见原文） |
| 论文/项目 | https://la.disneyresearch.com/publication/robot-motion-diffusion-model-motion-generation-for-robotic-characters/ |

## 评测与指标

- 本条目为 161 篇清单索引条目，**未搬运原文量化 benchmark 与实机指标**；评测口径与具体数值以原文 PDF / 项目页为准。
- 评测原始出处：[原文 / 项目页](https://la.disneyresearch.com/publication/robot-motion-diffusion-model-motion-generation-for-robotic-characters/)（见上方「核心信息」表「论文/项目」一行）。
- 横向评测对照请回到 [分类 hub](../overview/loco-manip-161-category-04-generative-language-trajectory.md) 与 [技术地图](../overview/humanoid-loco-manip-161-papers-technology-map.md)。

## 结论

**这是把生成式运动模型对准「角色机器人」的一次落地：扩散负责在多模态动作分布里给出可选解，RL 与行为克隆负责把这些解压回可执行范围。**

- 真正起作用的是条件生成：一个指令对应多种合理运动时，扩散/流匹配采样比确定性回归更贴合问题结构。
- 输入含接触力/触觉信号与仿真交互数据，说明生成不是纯运动学层面的，还要顾及接触可行性。
- 服务对象是 robotic characters 而非通用操作平台，这决定了它在 161 篇里落在 **04 生成式运动、语言控制与轨迹规划**，而非视觉操作或遥操作分支。
- 本页机构与发表日期均标注「见原文」，量化 benchmark 与实机指标同样以 [原文 / 项目页](https://la.disneyresearch.com/publication/robot-motion-diffusion-model-motion-generation-for-robotic-characters/) 为准。

## 与其他工作对比

- 与 [humanoid-loco-manip-161-papers-technology-map](../overview/humanoid-loco-manip-161-papers-technology-map.md)、[loco-manip-161-category-04-generative-language-trajectory](../overview/loco-manip-161-category-04-generative-language-trajectory.md)、[loco-manipulation](../tasks/loco-manipulation.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 常见误区与局限

1. 161 篇策展条目提供 **地图坐标**；量化 benchmark 与实机指标以原文 PDF / 项目页为准。
2. Loco-manip 单篇工作不自动解决 **底层 WBC 鲁棒性**；须与运控/接触控制对照。

## 关联页面

- [策略优化](../methods/policy-optimization.md) — 延伸阅读，了解策略学习的优化目标。

## 关联页面

- 技术地图：[humanoid-loco-manip-161-papers-technology-map.md](../overview/humanoid-loco-manip-161-papers-technology-map.md)
- 分类 hub：[loco-manip-161-category-04-generative-language-trajectory.md](../overview/loco-manip-161-category-04-generative-language-trajectory.md)
- 原始 source：[loco_manip_161_survey_102_robot-motion-diffusion-model.md](../../sources/papers/loco_manip_161_survey_102_robot-motion-diffusion-model.md)

## 参考来源

- [loco_manip_161_survey_102_robot-motion-diffusion-model.md](../../sources/papers/loco_manip_161_survey_102_robot-motion-diffusion-model.md) — 161 篇策展摘录
- [humanoid_loco_manip_161_catalog.md](../../sources/papers/humanoid_loco_manip_161_catalog.md)
- [wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md)

## 推荐继续阅读

- [Loco-Manipulation 任务页](../tasks/loco-manipulation.md)
