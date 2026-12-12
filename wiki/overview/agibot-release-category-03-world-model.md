---
type: overview
tags: [agibot, world-models, simulation, category-hub, survey]
status: complete
updated: 2026-12-12
summary: "智元 2026-06 发布 · 03 世界模型 — GE-Sim 2.0 如何把动作条件世界推向可交互训练环境？"
related:
  - ./agibot-june-2026-release-technology-map.md
  - ./agibot-release-category-02-sim-training-eval.md
  - ./robot-world-models-training-loop-taxonomy.md
  - ../entities/ge-sim-2.md
  - ../methods/generative-world-models.md
original:
  - ../../sources/blogs/wechat_embodied_ai_lab_agibot_june_2026_release.md
sources:
  - ../../sources/blogs/wechat_embodied_ai_lab_agibot_june_2026_release.md
---

# 智元发布分类 03：世界模型

> **分类页**：**03 世界模型**；总地图见 [智元 2026-06 发布技术地图](./agibot-june-2026-release-technology-map.md)。

## 一句话定义

GE-Sim 2.0 是这轮发布中预测动作后环境变化的视频世界模型；与刚体场景模拟器是不同工具。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 学习环境动态以供想象/规划的世界模型 |
| VLM | Vision-Language Model | 视觉-语言多模态大模型 |
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略 |

## 为什么重要

把感知条件、动作输入与后续状态预测分开，有助于检验生成环境能否为评测或训练提供有效反馈。

## 核心原理：核心问题

**世界模型能否响应动作并进入训练闭环？** 智元区分 **世界动作模型**（动作如何改变世界）与 **世界模拟器**（可交互、可推演、可训练的环境）。

## 本组项目（1 个）

| # | 项目 | Wiki 实体 |
|---|------|-----------|
| 03 | GE-Sim 2.0 | [ge-sim-2.md](../entities/ge-sim-2.md) |

## 文内强调（策展）

| 能力 | 含义 |
|------|------|
| 动作条件建模 | 动作后环境须随之变化 |
| Eval / RL / Teleop in WM | 在世界模型内评测、强化学习、遥操作 |
| 通用奖励模型 | 文本评估生成状态，推进训练闭环 |
| 谨慎态度 | 训练场能否替代足够多真机交互 **仍待迁移验证** |

## 与 Genie Sim 3.0 分工

| 项目 | 侧重 |
|------|------|
| Genie Sim 3.0 | **刚体/场景级** 仿真训练与 benchmark |
| GE-Sim 2.0 | **视频世界模型** 闭环 rollout 与内置 critic |

## 架构与路线图

```mermaid
flowchart TD
    Root["智元仿真与世界模型分工"] --> GS["Genie Sim 3.0: 刚体/场景级仿真训练与 benchmark"]
    Root --> GE["GE-Sim 2.0: 视频世界模型闭环 rollout"]
    GE --> Act["动作条件建模 (动作后环境随之变化)"]
    Act --> Loop["世界模拟器训练场 (Eval / RL / Teleop in WM)"]
    Loop --> Critic["内置通用奖励模型 (文本评估生成状态)"]
    Critic --> Loop
    Loop --> Verify["真机交互替代能力仍待迁移验证"]
```

## 工程实践

评估时固定动作、初始状态和视角，分别测生成反馈稳定性与真机迁移成功率；不要用视频流畅度替代接触有效性。

## 局限与风险

原文列出的多视角一致性、奖励和闭环是计划或报告能力边界，不意味着所有真机接触都已复现。

## 关联页面

- [世界模型训练闭环 taxonomy](./robot-world-models-training-loop-taxonomy.md)
- [仿真训练与评测](./agibot-release-category-02-sim-training-eval.md)

## 参考来源

- 读仓内 199 行完整作者原刊，GE-Sim 一节强调动作条件视频预测，而 Genie Sim 3.0 一节讨论仿真训练与评测；两者不合并计结果。

- [wechat_embodied_ai_lab_agibot_june_2026_release.md](../../sources/blogs/wechat_embodied_ai_lab_agibot_june_2026_release.md)
- [ge_sim_2_arxiv_2605_27491.md](../../sources/papers/ge_sim_2_arxiv_2605_27491.md)

## 推荐继续阅读

- [GE-Sim 2.0 项目页](https://ge-sim-v2.github.io/)
