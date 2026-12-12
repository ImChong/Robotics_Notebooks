---
type: overview
tags: [egocentric, ego-survey, category-hub, world-models, humanoid, contact]
status: complete
updated: 2026-09-15
summary: "Ego 9 篇专题 · 03 世界模型（2 篇）— 长时程须区分世界变化与自我运动；Ego-Vision WM 服务接触规划，WEM 解耦 world/ego 视频演化。"
related:
  - ./ego-9-papers-technology-map.md
  - ./ego-category-02-human-to-robot.md
  - ./ego-category-04-ego-exo-fusion.md
  - ./robot-world-models-training-loop-taxonomy.md
  - ../methods/generative-world-models.md
  - ../entities/paper-hrl-stack-33-ego-vision-world-model-for-humanoid.md
  - ../entities/paper-wem-world-ego-modeling.md
sources:
  - ../../sources/papers/ego-world-models-primary-pair.md
  - ../../sources/blogs/wechat_embodied_ai_lab_ego_9_papers_survey.md
  - ../../sources/papers/ego_9_papers_catalog.md
  - ../../sources/papers/ego_survey_06_ego_vision_world_model.md
  - ../../sources/papers/ego_survey_07_wem.md
original: ../../sources/papers/ego-world-models-primary-pair.md
---

# Ego 分类 03：世界模型

> **分类页**：**03 世界模型**；总地图见 [Ego 9 篇技术地图](./ego-9-papers-technology-map.md)。

## 一句话定义

按预测目标区分计划接触的世界模型和分离自我运动/世界变化的预测模型。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Ego | Egocentric Vision | 第一人称视角感知与控制 |
| WM | World Model | 学习环境动态以供想象/规划的世界模型 |
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |

## 核心问题

**为什么世界模型也开始区分 ego 和 world？** 相机运动、身体运动与环境/物体变化混在同一预测流里，长时程 rollout 易漂移。

## 本组论文（2 篇）

| # | 工作 | Wiki 实体 | Source |
|---|------|-----------|--------|
| 06 | Ego-Vision World Model | [paper-hrl-stack-33](../entities/paper-hrl-stack-33-ego-vision-world-model-for-humanoid.md) | [source](../../sources/papers/ego_survey_06_ego_vision_world_model.md) |
| 07 | WEM | [paper-wem](../entities/paper-wem-world-ego-modeling.md) | [source](../../sources/papers/ego_survey_07_wem.md) |

## 架构与路线图

```mermaid
flowchart TD
    Prob["痛点: 相机运动、身体运动与物体变化混在同一预测流导致长时程漂移"] --> Split["区分自我运动 (Ego) 与世界变化 (World)"]
    Split --> P1["Ego-Vision World Model: 服务人形接触规划"]
    Split --> P2["WEM: 解耦 world / ego 视频演化"]
    P1 --> Goal["抑制长时程 rollout 漂移"]
    P2 --> Goal
```

## 两篇原文核对：世界模型预测的对象

Ego-VCP 将自我视角深度和本体观测编码为状态，在潜空间用采样 MPC 做接触规划；WEM 的核心是分离由相机/身体动作与由外部环境变化引起的视频演化。接触成功和视频预测一致性是不同的验证目标，不能共用一个误差阈值。

## 为什么重要

相机变化预测准确并不保证动作与真实接触状态一致。

## 核心原理

先确定预测输出会被采样规划器消费，还是用于可控视频/数据生成，再选择时域与观察指标。

## 工程实践

分别固定本体观测、相机动作和环境动作，记录规划成功与预测一致性。

## 局限

两篇工作不是共享机器人控制协议和安全测试。

## 推荐继续阅读

理解 [世界模型训练闭环](./robot-world-models-training-loop-taxonomy.md) 如何将数据、预测与验证指标对齐。

## 关联页面

- [机器人世界模型训练闭环](./robot-world-models-training-loop-taxonomy.md)
- [人形 RL 身体系统栈](./humanoid-rl-motion-control-body-system-stack.md)

## 参考来源
- [本轮一手资料核对](../../sources/papers/ego-world-models-primary-pair.md)

- [wechat_embodied_ai_lab_ego_9_papers_survey.md](../../sources/blogs/wechat_embodied_ai_lab_ego_9_papers_survey.md)
- [ego_9_papers_catalog.md](../../sources/papers/ego_9_papers_catalog.md)
