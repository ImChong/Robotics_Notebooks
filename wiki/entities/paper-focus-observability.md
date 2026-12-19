---
type: entity
project_id: paper-focus-observability
arxiv: "2612.29411"
project: https://focus-observability.github.io/
status: complete
updated: 2026-12-19
tags: [robotics, robot-learning-data-pipelines, imitation-learning]
summary: "判断示范里决定动作的线索是否真的出现在部署策略能看到的输入中。"
original: ../../sources/papers/paper-focus-observability.md
sources:
  - ../../sources/papers/paper-focus-observability.md
related:
  - ../methods/robot-learning-data-pipelines.md
  - ../methods/imitation-learning.md
---

# FOCUS：按动作可观测性筛选机器人示范 / What Your Policy Cannot See: Robot Data Curation via Observability Estimation

## 一句话定义

判断示范里决定动作的线索是否真的出现在部署策略能看到的输入中。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| CMI | Conditional Mutual Information | 给定策略观测后辅助观测提供的动作信息 |

## 为什么重要

成功示范也可能依赖侧视相机或示范者看见的线索。策略只拿腕部视角时，这些样本可能像互相矛盾的动作标签。

## 方法与核心原理

比较有无辅助观测的动作预测，将辅助观测给动作带来的额外信息用条件互信息刻画；用估计分数排序并筛选轨迹，再用保留数据微调策略。

```mermaid
flowchart TD
  N0["策略观测及辅助观测"] --> N1
  N1["估计额外动作信息"] --> N2
  N2["按轨迹分数筛选"] --> N3
  N3["用保留样本训练并闭环验证"]
```

## 评测与对比

六项操作任务用排名靠前的 60% 示范微调 π0.5，平均比用全量数据高 20.5 个百分点。

### 原文补充核对

算法 1 每个有效时刻从带辅助输入的混合高斯抽 1,024 个样本，估计两个动作密度的负 KL 后按轨迹平均排序。历史辅助取 t−40，两种辅助观测都不交给部署策略。图 4 的 +20.5 个百分点是额外视角 +17.2、历史 +23.8 的平均，六项任务等权；每种配置只训一份策略。两路观测同时遗漏关键线索时，得分仍可能虚高。

## 工程实践

先固定评测任务与对照配置，分别保存策略和执行环境版本，再按论文的统计口径对照数据。

## 局限

辅助观测须能提供政策输入漏掉的动作线索。低分不是示范动作本身错误；固定保留比例可能损失长尾覆盖，需逐任务校准。

## 关联

- [Robot Learning Data Pipelines](../methods/robot-learning-data-pipelines.md)
- [Imitation Learning](../methods/imitation-learning.md)


## 参考来源与继续阅读

- [作者原文](https://arxiv.org/abs/2612.29411v1) · [核对记录](../../sources/papers/paper-focus-observability.md)
