---
type: entity
tags: [paper, awesome-affordance-learning, affordance-learning, embodied-ai]
status: complete
updated: 2026-12-12
project_id: aff-affordance-detection-for-task-specific-grasping-using-de
url: "https://ieeexplore.ieee.org/abstract/document/8239542"
venue: "Humanoids 2017"
summary: "从完整或单视角三维点云估计用途、物类和姿态，再把这些估计变成任务抓取约束。"
related:
  - ../entities/paper-affordance-learning-embodied-ai-survey.md
  - ../overview/affordance-awesome-technology-map.md
  - ../tasks/manipulation.md
  - ../methods/vla.md
sources:
  - ../../sources/papers/aff_source_taskspec_full.md
  - ../../sources/papers/affordance_awesome_affordance-detection-for-task-specific-grasping-using-de.md
  - ../../sources/papers/affordance_awesome_catalog.md
  - ../../sources/repos/awesome-affordance-learning.md
original: ../../sources/papers/aff_source_taskspec_full.md
---

# Affordance Detection for Task-Specific Grasping Using Deep Learning / 用于任务专用抓取的深度可供性检测

## 一句话定义

从完整或单视角三维点云估计用途、物类和姿态，再把这些估计变成任务抓取约束。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| Affordance | Action possibility | 对象或环境在给定条件下可支持的交互 |
| RGB-D | Red–Green–Blue and Depth | 同时包含彩色和深度的观测 |
| IoU | Intersection over Union | 预测区域和标注区域交并比 |

## 为什么重要

为倒水抓瓶与为递交抓瓶需要的接触位置可以不同，通用抓取稳定性无法代替任务条件。

## 核心机制（方法）

三维卷积网络在体素化输入上估计用途、对象类别和朝向，将对象用途与其部位关联；规划器用手指接触、物体几何和任务限制筛选抓取。用途预测与抓取约束求解是不同环节。

```mermaid
flowchart LR
  N0["三维点云"] --> N1
  N1["体素与用途估计"] --> N2
  N2["部位和抓持约束"] --> N3
  N3["规划姿态"]
```

## 实验与评测

第 VI 节覆盖 10 个对象类别和 5 类任务的合成点云。图 16 的可供性整体 AUC 在完整、部分点云分别为 0.8461 和 0.7792；图 17/18 的分类和姿态准确率不能当作抓取成功率。

## 与其他工作对比

完整训练直接用于部分点云时，图 17 分类准确率为 0.62；部分训练并评测部分点云时为 0.78，说明域匹配不能忽略。

## 工程实践

将 affordance、物体几何姿态、接触候选点等中间量记录出来，分别核查感知和规划失败。

### 源码运行时序图

本次未核实该论文有可审计的官方训练或部署源码。

## 局限与适用边界

测试说明未见实例来自固定的对象类别；规划展示不能当作真实机器人跨任务闭环验证。

## 结论

从完整或单视角三维点云估计用途、物类和姿态，再把这些估计变成任务抓取约束。实际应用要独立检查论文的中间预测和最终动作，不能将二者当作同一验收指标。

## 关联页面

- [机器人操作任务](../tasks/manipulation.md)：补上区域感知到接触、规划和执行之间的环节。
- [视觉语言动作模型](../methods/vla.md)：区分语义或部件预测，与能在时序闭环中执行的策略。
- [可供性学习综述](paper-affordance-learning-embodied-ai-survey.md)。
- [可供性技术地图](../overview/affordance-awesome-technology-map.md)。

## 参考来源

- [论文全文](https://www.cs.columbia.edu/~allen/S19/Student_Papers/kragic_affordance_grasp_planning.pdf)；[原文与核对记录](../../sources/papers/aff_source_taskspec_full.md)。
- [原有策展索引](../../sources/papers/affordance_awesome_affordance-detection-for-task-specific-grasping-using-de.md)（只用来保留分类和历史来源）。

## 推荐继续阅读

先从原文的实验协议复核上文对照，再用[可供性技术地图](../overview/affordance-awesome-technology-map.md)对照不同监督与输出模态。
