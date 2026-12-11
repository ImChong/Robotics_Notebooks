---
type: entity
tags: [paper, egocentric, ego-survey, embodied-ai, meta]
status: complete
updated: 2026-12-10
venue: "2026 · 项目"
code: "https://e3c-videogen.github.io/"
summary: "3D 环境记忆 + ego/exo 人体姿态控制的第一视角视频生成，服务可推演的世界片段而非短视频观感。"
original: ../../sources/papers/ego_survey_09_e3c.md
sources:
  - ../../sources/papers/ego_survey_09_e3c.md
  - ../../sources/blogs/wechat_embodied_ai_lab_ego_9_papers_survey.md
  - ../../sources/papers/ego_9_papers_catalog.md
related:
  - ../overview/ego-9-papers-technology-map.md
  - ../overview/ego-category-04-ego-exo-fusion.md
---

# E³C

**E³C** 收录于 [具身智能研究室 · Ego 9 篇专题](https://mp.weixin.qq.com/s/4JQ1xa-cJ7J1ep_e4txNnA) **第 09/9** 篇，归类为 **04 Ego+Exo**。

## 一句话定义

3D 环境记忆 + ego/exo 人体姿态控制的第一视角视频生成，服务可推演的世界片段而非短视频观感。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Ego | Egocentric Vision | 第一人称视角感知与控制 |
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |

## 为什么重要

- E³C 讨论的是可控第一视角视频生成。它的关键词有三个：3D environmental memory、ego human control、exo human control。
- 这篇让我比较在意的是，第一视角视频生成不能只追求画面像。Ego 视频里相机和身体绑定，视角变化快，遮挡多，人的动作还经常只露出一部分。如果没有 3D 环境记忆，生成视频很容易在空间上漂。

## 核心机制（归纳）

### 1）策展导读要点

E³C 讨论的是可控第一视角视频生成。它的关键词有三个：3D environmental memory、ego human control、exo human control。

### 2）策展导读要点

这篇让我比较在意的是，第一视角视频生成不能只追求画面像。Ego 视频里相机和身体绑定，视角变化快，遮挡多，人的动作还经常只露出一部分。如果没有 3D 环境记忆，生成视频很容易在空间上漂。

### 3）策展导读要点

放到机器人里看，这件事更明显。机器人要靠世界模型想象未来，生成出来的未来不能只是好看，还要能保持场景结构、身体动作和物体变化的一致。

### 方法流程图

```mermaid
flowchart LR
    A["3D 环境记忆 (保持空间结构一致)"] --> D["可控第一视角世界视频生成"]
    B["Ego 人体姿态控制"] --> D
    C["Exo 人体姿态控制"] --> D
    D --> E["保持场景、动作与物体变化一致的未来推演"]
```

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 09/9 |
| 分组 | 04 Ego+Exo |
| 出处 | 2026 · 项目 |
| 论文/项目 | <https://e3c-videogen.github.io/> |

## 结论

**E³C 把第一视角视频生成的评判标准从「画面像不像」改成「空间稳不稳」：3D 环境记忆存在的理由，是让生成的未来可被推演，而不是好看。**

- 方法骨架由三个关键词撑起：**3D environmental memory** 提供空间一致性，**ego human control** 与 **exo human control** 提供人体姿态的可控性。
- 问题动机来自 ego 视频本身的性质：相机与身体绑定、视角变化快、遮挡多、人的动作常只露出一部分——没有 3D 记忆，生成结果很容易在空间上漂。
- 放到机器人语境里，这条标准直接对应世界模型的可用性：想象出的未来必须保持 **场景结构、身体动作与物体变化** 的一致，观感达标不等于可推演。
- 边界：本页为策展编译，量化 benchmark 与消融以原文 / 项目页为准；Ego 视频仍须经重建、对齐、重定向与物理过滤才能变成策略数据。

## 实验与评测

- 本页在公众号/survey **策展编译**基础上补充机制归纳；**量化 benchmark、消融与实机指标以原文 PDF / 项目页为准**（链接见 [参考来源](#参考来源)）。
- 与同栈姊妹篇对照时，请回到对应 **技术地图 / 42 篇栈 / BFM 地图 / VLN 地图** 总览中的实验段落。

## 与其他工作对比

- 与 [ego-9-papers-technology-map](../overview/ego-9-papers-technology-map.md)、[ego-category-04-ego-exo-fusion](../overview/ego-category-04-ego-exo-fusion.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 常见误区与局限

1. Ego 视频不会天然等于机器人策略数据；须经过重建、对齐、重定向与物理过滤。

## 关联页面

- 技术地图：[ego-9-papers-technology-map.md](../overview/ego-9-papers-technology-map.md)
- 分类 hub：[ego-category-04-ego-exo-fusion.md](../overview/ego-category-04-ego-exo-fusion.md)
- 原始 source：[ego_survey_09_e3c.md](../../sources/papers/ego_survey_09_e3c.md)
- [Generative World Models (生成式世界模型)](../methods/generative-world-models.md)：E³C 结合 3D 环境记忆与 ego/exo 人体姿态控制生成空间结构一致的第一视角未来视频，服务面向具身推演的生成式世界模型。
- [Video Generation and Editing Workflow · 视频生成与编辑流程](../methods/video-generation-workflow.md)：E³C 以 3D 场景记忆和双视角人体控制作为条件约束第一视角视频生成，保障快速视角变化下的场景与动作时空一致性。

## 参考来源

- [ego_survey_09_e3c.md](../../sources/papers/ego_survey_09_e3c.md) — Ego 9 篇策展摘录
- [ego_9_papers_catalog.md](../../sources/papers/ego_9_papers_catalog.md) — 9 篇总表
- [wechat_embodied_ai_lab_ego_9_papers_survey.md](../../sources/blogs/wechat_embodied_ai_lab_ego_9_papers_survey.md) — 微信公众号编译导读
- 论文/项目：<https://e3c-videogen.github.io/>

## 推荐继续阅读

- [Ego 9 篇技术地图](../overview/ego-9-papers-technology-map.md)
- [人形 RL 身体系统栈](../overview/humanoid-rl-motion-control-body-system-stack.md)
