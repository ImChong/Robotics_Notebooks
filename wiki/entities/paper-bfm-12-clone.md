---
type: entity
tags: [paper, bfm, behavior-foundation-model, awesome-bfm-papers, stanford]
status: complete
updated: 2026-12-11
venue: "2025 · CoRL"
code: https://github.com/humanoid-clone/CLONE/
summary: "长时程闭环遥操作；片段演示不足以支撑复杂任务级 BFM 数据。"
related:
  - ../concepts/behavior-foundation-model.md
  - ../overview/bfm-41-papers-technology-map.md
  - ../overview/bfm-category-02-goal-conditioned-learning.md
  - ../tasks/teleoperation.md
sources:
  - ../../sources/papers/bfm_awesome_clone_corl_2025.md
  - ../../sources/papers/bfm_awesome_41_catalog.md
  - ../../sources/blogs/wechat_embodied_ai_lab_bfm_41_papers_survey.md
original: ../../sources/papers/bfm_awesome_clone_corl_2025.md
---

# CLONE

**CLONE** 收录于 [awesome-bfm-papers](https://github.com/friedrichyuan/awesome-bfm-papers) **第 12/41** 篇，归类为 **02 Goal-conditioned 学习**（2025 · CoRL）。

## 一句话定义

长时程闭环遥操作；片段演示不足以支撑复杂任务级 BFM 数据。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| BFM | Behavior Foundation Model | 大规模行为数据预训练的可复用全身行为先验 |
| AMP | Adversarial Motion Prior | 用对抗判别约束状态转移接近专家运动分布的先验 |

## 为什么重要

- 长时程闭环遥操作；片段演示不足以支撑复杂任务级 BFM 数据。
- 在 [BFM 41 篇技术地图](../overview/bfm-41-papers-technology-map.md) 中属于 **02 Goal-conditioned 学习**（#12/41）。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 12/41 |
| 分组 | 02 Goal-conditioned 学习 |
| 出处 | 2025 · CoRL |
| 论文 | <https://proceedings.mlr.press/v305/li25h.html> |
- **代码/项目：** <https://github.com/humanoid-clone/CLONE/>

## 核心机制（归纳）

### 1）策展导读要点

以 **goal / reference / command** 为条件训练全身跟踪或交互策略，扩展人形可执行动作库。

### 2）策展导读要点

数据侧常融合 MoCap、视频、遥操作与 HOI；控制侧强调 **抗扰、恢复与跨参考泛化**。

### 3）策展导读要点

在 BFM taxonomy 中回答「身体能覆盖多少目标条件技能」。

### 方法流程图

```mermaid
flowchart LR
    A["长时程闭环遥操作采集"] --> B["融合 MoCap / 视频 / HOI 数据"]
    B --> C["Goal / Command 条件全身策略训练"]
    C --> D["闭环抗扰恢复与跨参考任务执行"]
```

## 结论

**CLONE 的论点是数据形态问题：任务级 BFM 需要的是长时程闭环遥操作数据，零散片段演示撑不起复杂任务。**

- 它所属的路线是 **goal / reference / command 条件化** 的全身跟踪与交互策略，数据侧融合 MoCap、视频、遥操作与 HOI，控制侧看抗扰、恢复与跨参考泛化。
- 边界要摆明：goal-conditioned 跟踪不等于无限技能，仍受数据分布、接触建模与实机 Sim2Real 约束——闭环遥操作扩的是 **数据覆盖**，不是物理可行域。
- 工程状态可查：2025 · CoRL，代码开放于 <https://github.com/humanoid-clone/CLONE/>；本页为清单坐标（#12/41，**02 Goal-conditioned 学习**），量化 benchmark 与实机指标以原文与项目页为准。

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

## 常见误区与局限

1. Goal-conditioned 跟踪不等于 unlimited skills：仍受数据分布、接触建模与实机 Sim2Real 约束。

## 实验与评测

- 本页在公众号/survey **策展编译**基础上补充机制归纳；**量化 benchmark、消融与实机指标以原文 PDF / 项目页为准**（链接见 [参考来源](#参考来源)）。
- 与同栈姊妹篇对照时，请回到对应 **技术地图 / 42 篇栈 / BFM 地图 / VLN 地图** 总览中的实验段落。

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant V as VisionWrapper (avp_stream / VUER)
    participant L as deploy/onboard (FAST_LIO + Localization)
    participant U as unitree_ros2 机载控制
    participant G as Unitree G1 实机
    V->>U: 通过头部/手部遥操作流发布相对位姿目标（deploy/README.md）
    L->>U: 基于机载激光雷达里程计实时校正 G1 全局位置漂移
    U->>G: 将闭合位置目标与关节状态指令下发实机执行（注：训练及 RoboVerse 仿真代码标注 TODO 暂未公开）
```
上述时序依据 `humanoid-clone/CLONE` 已公开的实机部署栈（`deploy/README.md`、`VisionWrapper` 与 `deploy/onboard`）；仓库中标注训练与仿真推理部分仍为待发布状态（部分开源）。

## 与其他工作的对比

| 对比维度 | CLONE（本文，CoRL 2025） | [TWIST](./paper-twist.md) / [TWIST2](./paper-twist2.md) | 片段式全身跟踪（如 [PHC](./phc.md)） | [HOVER](./paper-bfm-14-hover.md) |
|---|---|---|---|---|
| **核心侧重** | **长时程闭环遥操作**，解决片段演示不足以支撑任务级 BFM 数据的问题 | 面向全身遥操与高精度运动跟踪接口 | 覆盖大规模短片段 MoCap 动作库复现 | 多模式全身控制统一接口 |
| **数据与闭环形态** | 融合 MoCap / 视频 / HOI 与长时程闭环遥操作链路（含机载视觉封装） | 强调低延迟全身重定向与遥操作执行 | 静态动作库跟踪，不直接面向长时程交互闭环采数 | 兼顾多命令源切换与蒸馏 |
| **开源可见边界** | 已公开实机部署栈（`deploy/onboard`、`VisionWrapper`），训练/仿真推理待发布 | 各自仓库覆盖全身控制/遥操入口 | 偏仿真角色/人形动作跟踪基线 | 面向多接口统一蒸馏 |

## 关联页面

- 技术地图：[bfm-41-papers-technology-map.md](../overview/bfm-41-papers-technology-map.md)
- BFM 概念：[behavior-foundation-model.md](../concepts/behavior-foundation-model.md)
- 原始 source：[bfm_awesome_clone_corl_2025.md](../../sources/papers/bfm_awesome_clone_corl_2025.md)
- [Whole-Body Motion Tracking · 人形全身动作跟踪](../methods/whole-body-motion-tracking.md)：CLONE 围绕目标与指令条件化的全身动作跟踪及交互策略训练，强调人形机器人在长时程任务中的闭环抗扰与恢复。
- [Loco-Manipulation (移动操作)](../tasks/loco-manipulation.md)：CLONE 通过长时程闭环全身遥操作采集移动操作交互数据，以弥补零散片段演示在复杂人形任务级策略学习中的不足。

## 参考来源

- [bfm_awesome_clone_corl_2025.md](../../sources/papers/bfm_awesome_clone_corl_2025.md) — awesome-bfm 策展摘录
- [bfm_awesome_41_catalog.md](../../sources/papers/bfm_awesome_41_catalog.md) — 41+10 总表
- [wechat_embodied_ai_lab_bfm_41_papers_survey.md](../../sources/blogs/wechat_embodied_ai_lab_bfm_41_papers_survey.md) — 微信公众号编译导读
- 论文：<https://proceedings.mlr.press/v305/li25h.html>

## 推荐继续阅读

- [机器人论文阅读笔记：CLONE](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/07_Teleoperation/CLONE__Closed-Loop_Whole-Body_Humanoid_Teleoperation_for_Long-Horizon_Tasks/CLONE__Closed-Loop_Whole-Body_Humanoid_Teleoperation_for_Long-Horizon_Tasks.html)
- [awesome-bfm-papers](https://github.com/friedrichyuan/awesome-bfm-papers) — 完整列表与数据集表
- [A Survey of Behavior Foundation Model](https://arxiv.org/abs/2506.20487) — TPAMI 2025 综述
