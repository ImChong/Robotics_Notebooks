---
type: entity
tags: [paper, awesome-affordance-learning, affordance-learning, embodied-ai]
status: complete
updated: 2026-12-12
project_id: aff-towards-affordance-detection-for-robot-manipulation-usin
url: "https://link.springer.com/article/10.1007/s10514-018-9787-5"
venue: "Autonomous Robots 2019"
summary: "把共享可供性的邻接曲面组成物体部件，再利用部件形状识别新实例的可供性。"
related:
  - ../entities/paper-affordance-learning-embodied-ai-survey.md
  - ../overview/affordance-awesome-technology-map.md
  - ../tasks/manipulation.md
  - ../methods/vla.md
sources:
  - ../../sources/papers/aff_source_parts_full.md
  - ../../sources/papers/affordance_awesome_towards-affordance-detection-for-robot-manipulation-usin.md
  - ../../sources/papers/affordance_awesome_catalog.md
  - ../../sources/repos/awesome-affordance-learning.md
original: ../../sources/papers/aff_source_parts_full.md
---

# Towards Affordance Detection for Robot Manipulation Using Affordance for Parts and Parts for Affordance / 用可供性分部件，再用部件认可供性

## 一句话定义

把共享可供性的邻接曲面组成物体部件，再利用部件形状识别新实例的可供性。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| Affordance | Action possibility | 对象或环境在给定条件下可支持的交互 |
| RGB-D | Red–Green–Blue and Depth | 同时包含彩色和深度的观测 |
| IoU | Intersection over Union | 预测区域和标注区域交并比 |

## 为什么重要

整件物体的类别不一定足以决定怎么操作；局部部件有跨物体复用的机会。

## 核心机制（方法）

对 RGB-D 投影点云只使用深度几何，先分局部平面片。标注中共享一组可供性的相连片构成训练部件，词典记录片型和部件类型；推断时用 MRF 结合片型频率与邻片曲率预测部件，再用部件级形状描述训练可供性分类器。

```mermaid
flowchart LR
  N0["深度点云"] --> N1
  N1["曲面片与部件词典"] --> N2
  N2["MRF 分件"] --> N3
  N3["部件用途分类"] --> N4
  N4["候选抓持"]
```

## 实验与评测

表 2 的新实例两折测试平均排序加权 F 值为 0.28，所列 ResNet 为 0.14。表 10 的真机多物体场景抓取平均 90%，是给定类别后抓住并抬起的代理验证，不是工具用途完成率。

## 与其他工作对比

论文把新实例和新类别拆为两个切分，也比较不使用可供性监督的 LCCP 分件；不能拿新实例的平均数替代新类别。

## 工程实践

上游应校验点云法向和地面移除，并分别产出分件和用途置信度；真机实验固定夹爪朝向，替换物体或机体需重验接触位姿。

### 源码运行时序图

本次未核实该论文有可审计的官方训练或部署源码。

## 局限与适用边界

单视角的薄片和遮挡区易误分，相邻部件约束和多视角是讨论中的改进方向；舀取或盛液本身没有通过抓起动作验证。

## 结论

把共享可供性的邻接曲面组成物体部件，再利用部件形状识别新实例的可供性。实际应用要独立检查论文的中间预测和最终动作，不能将二者当作同一验收指标。

## 关联页面

- [机器人操作任务](../tasks/manipulation.md)：补上区域感知到接触、规划和执行之间的环节。
- [视觉语言动作模型](../methods/vla.md)：区分语义或部件预测，与能在时序闭环中执行的策略。
- [可供性学习综述](paper-affordance-learning-embodied-ai-survey.md)。
- [可供性技术地图](../overview/affordance-awesome-technology-map.md)。

## 参考来源

- [论文全文](https://iis.uibk.ac.at/public/papers/Rezapour-2019-AR.pdf)；[原文与核对记录](../../sources/papers/aff_source_parts_full.md)。
- [原有策展索引](../../sources/papers/affordance_awesome_towards-affordance-detection-for-robot-manipulation-usin.md)（只用来保留分类和历史来源）。

## 推荐继续阅读

先从原文的实验协议复核上文对照，再用[可供性技术地图](../overview/affordance-awesome-technology-map.md)对照不同监督与输出模态。
