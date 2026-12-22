---
title: 人形接触与角色化控制实践指南
type: query
status: complete
created: 2026-05-21
updated: 2026-12-22
summary: 接触丰富人形控制与角色化/娱乐机器人路线工程选型：区分柔顺运动跟踪、触觉模仿学习、语言标注全身动作数据生成和角色表演平台。
original:
  - ../../sources/papers/gentlehumanoid_upper_body_compliance.md
  - ../../sources/papers/humanoid_touch_dream.md
  - ../../sources/blogs/claw_unitree_g1_language_annotated_motion_data.md
  - ../../sources/papers/being_h07.md
  - ../../sources/papers/disney_olaf_character_robot.md
  - ../../sources/papers/hipan.md
  - ../../sources/papers/zest.md
  - ../../sources/papers/efgcl-arxiv-2605-10063v1.md
sources:
  - ../../sources/papers/gentlehumanoid_upper_body_compliance.md
  - ../../sources/papers/humanoid_touch_dream.md
  - ../../sources/blogs/claw_unitree_g1_language_annotated_motion_data.md
  - ../../sources/papers/being_h07.md
  - ../../sources/papers/disney_olaf_character_robot.md
  - ../../sources/papers/hipan.md
  - ../../sources/papers/zest.md
  - ../../sources/papers/efgcl-arxiv-2605-10063v1.md
  - ../../sources/papers/motion_control_projects.md
---

> **Query 产物**：本页由以下问题触发：「做人形接触交互或角色化表演控制，该用哪条方法线？」
> 综合来源：[GentleHumanoid](../entities/paper-gentlehumanoid.md)、[Humanoid Transformer with Touch Dreaming](../methods/humanoid-transformer-touch-dreaming.md)、[Teleoperation](../tasks/teleoperation.md)

# 人形接触与角色化控制实践指南

## 一句话定义

先按控制目标区分受力时要保持柔顺、靠触觉调整操作、离线生成动作数据和复现角色表演，再选对应的输入与反馈。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| HTD | Humanoid Transformer with Touch Dreaming | 使用触觉辅助训练的操作策略 |
| MoCap | Motion Capture | 获取参考动作的途径 |
| WBC | Whole-Body Control | 协调全身运动和接触约束 |

## 为什么重要

表演主要关心动作和角色表现能否稳定复现。接触任务还要说明触觉何时采集、受力后谁修改参考、谁约束执行。动画跟踪误差无法回答这些问题。

## 核心机制

### 1. 柔顺运动跟踪

[GentleHumanoid](../entities/paper-gentlehumanoid.md) 把力/柔顺目标写进跟踪层，适合**推、扶、携带**等需要限制接触力的任务。通常在上游已有参考（MoCap / 遥操作）的前提下使用，而不是单独解决「无参考探索」。

### 2. 触觉条件策略学习

[Humanoid Transformer with Touch Dreaming](../methods/humanoid-transformer-touch-dreaming.md) 强调从**触觉遥操作数据**学习接触感知策略，与 [Tactile Impedance Control](../methods/tactile-impedance-control.md) 的阻抗控制视角形成「学习 vs 显式控制」对照。HTD 中，策略在训练时预测未来手部关节力与触觉潜变量；Touch Dreaming 的预测分支并非部署时的力控闭环。[下肢稳定控制器](../entities/paper-humanoid-touch-dream.md) 与上肢触觉策略也承担不同职责。

## 工程实践

- 触觉采样率与控制环是否对齐（见 [实时控制中间件指南](./real-time-control-middleware-guide.md)）
- 接触标签与视觉/本体是否时间同步
- Sim 中接触模型是否与真机一致（见 [Sim2Real 工程 Checklist](./sim2real-checklist.md#快速部署检查)）

---

## 角色化表演与相关方法

| 方法 | 原文任务 | 对当前问题的作用 |
|---|---|---|
| [Disney Olaf](../methods/disney-olaf-character-robot.md) | 按角色外形设计机构，用动画作跟踪参考 | 表演需同时检查姿态、热负荷与噪声 |
| [CLAW](../methods/claw.md) | 全身轨迹生成与语言标注 | 检查离线动作资产的覆盖范围 |
| [Being-H0.7](../methods/being-h07.md) | 从第一人称视频学习潜在世界动作模型 | 评估动作表征与任务迁移 |
| [HiPAN](../methods/hipan.md) | 四足深度导航与姿态自适应 | 参考上下层导航接口，跨本体要重新验证 |
| [ZEST](../methods/zest.md) | 参考动作上的残差控制 | 检查困难片段的跟踪稳定性 |
| [EFGCL](../methods/efgcl.md) | 用外力辅助推进动态动作课程 | 记录撤去辅助后动作能否独立完成 |

## 与其他层的组合

```text
遥操作/动捕 → GentleHumanoid（柔顺跟踪）→ 下游操作或导航
触觉 demo → HTD（训练时触觉预测辅助监督）→ 推理时动作头 + 独立下肢控制
角色平台 → Disney Olaf → 表演轨迹库 + 安全监控
```

运动跟踪通用选型见 [人形运动跟踪方法选型](./humanoid-motion-tracking-method-selection.md)。

---

## 局限与常见误区

1. **把角色机器人当研究通用平台**：表演稳定性 ≠ loco-manip 泛化。
2. **触觉策略无阻抗兜底**：真机建议保留 [Tactile Impedance Control](../methods/tactile-impedance-control.md) 或 WBC 力矩上限。
3. **接触丰富任务只用纯位置 tracking**：需要按任务评估柔顺跟踪、阻抗或可证实的力控策略，不能假设所有任务都可直接切换至 GentleHumanoid。
4. **把 CLAW 当在线力控器**：其目标是可组合、语言标注的全身运动**数据生成**，不替代真正的接触反馈与控制。

---

## 流程与架构图

```mermaid
flowchart TD
    Goal{"控制目标与应用场景?"} -->|已有 MoCap/遥操作参考且需柔顺力控| GH["GentleHumanoid: 柔顺运动跟踪 (推/扶/携带)"]
    Goal -->|触觉+视觉+本体同步示范学接触策略| HTD["HTD: 训练期 Touch Dreaming 辅助预测 -> 推理期动作头 + 独立下肢控制"]
    Goal -->|需要语言标注全身运动数据生成| CLAW["CLAW: MuJoCo 轨迹数据生成与标注管线 (非在线力控)"]
    Goal -->|角色化与娱乐表演平台| Char["Disney Olaf 的机构与动画跟踪"]
    Goal -->|导航与动作学习对照| Spec["HiPAN / Zest / EFGCL: 按论文假设选型"]
    GH & HTD --> Safe["上线前核查: 触觉控制环对齐 + 接触标签同步 + 阻抗/WBC 力矩上限兜底"]
```

## 参考来源

[GentleHumanoid](../../sources/papers/gentlehumanoid_upper_body_compliance.md) · [HTD](../../sources/papers/humanoid_touch_dream.md) · [CLAW](../../sources/blogs/claw_unitree_g1_language_annotated_motion_data.md) · [Being-H0.7](../../sources/papers/being_h07.md) · [Olaf](../../sources/papers/disney_olaf_character_robot.md) · [HiPAN](../../sources/papers/hipan.md) · [ZEST](../../sources/papers/zest.md) · [EFGCL](../../sources/papers/efgcl-arxiv-2605-10063v1.md)

- [运动控制开源项目笔记](../../sources/papers/motion_control_projects.md)
- [GentleHumanoid 论文实体](../entities/paper-gentlehumanoid.md) — 上身柔顺参考动力学、安全力阈值与真机交互边界（仓库核对更新于 2026-11-16）。
- [HTD 技术路线](../methods/humanoid-transformer-touch-dreaming.md) — 训练期 Touch Dreaming、部署期动作头及 LBC 分工（仓库核对更新于 2026-11-15）。
- [CLAW 数据生成管线](../methods/claw.md) — 区分语言标签轨迹数据生成和在线控制。

## 关联页面

- [GentleHumanoid](../entities/paper-gentlehumanoid.md)
- [Humanoid Transformer with Touch Dreaming](../methods/humanoid-transformer-touch-dreaming.md)
- [Tactile Impedance Control](../methods/tactile-impedance-control.md)
- [Being-H0.7](../methods/being-h07.md)、[Disney OLAF](../methods/disney-olaf-character-robot.md)
- [HiPAN](../methods/hipan.md)、[Zest](../methods/zest.md)、[EFGCL](../methods/efgcl.md)
- [CLAW](../methods/claw.md)
- [接触丰富操作指南](./contact-rich-manipulation-guide.md)
- [人形运动跟踪方法选型](./humanoid-motion-tracking-method-selection.md)

## 推荐继续阅读

- [HTD 的操作与下肢分工](../entities/paper-humanoid-touch-dream.md)
- [控制链路时间同步](./real-time-control-middleware-guide.md)
