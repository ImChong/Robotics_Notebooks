---
type: entity
status: complete
project_id: paper-execworld
arxiv: "2612.31059"
venue: arXiv
project: https://execworld.github.io/
updated: 2026-12-22
tags: [paper, robotics, manipulation, hit]
summary: "从具身视频建场景后，同时执行演示任务和额外探测任务，以执行证据修正仿真和策略。"
sources:
  - ../../sources/papers/execworld_arxiv_2612_31059.md
  - ../../sources/sites/execworld.md
original:
  - ../../sources/papers/execworld_arxiv_2612_31059.md
  - ../../sources/sites/execworld.md
related:
  - ../methods/generative-world-models.md
  - ../methods/embodied-agent-benchmarking.md
  - ../tasks/manipulation.md
  - paper-manicycle.md
  - paper-res-jepa.md
---

# ExecWorld：用操作执行反馈修正视频重建仿真｜ExecWorld: Sim-Ready World Modeling from Embodied Videos via Task-Execution Feedback

## 一句话定义

从具身视频建场景后，同时执行演示任务和额外探测任务，以执行证据修正仿真和策略。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| RGB | Red Green Blue | 单目彩色视频 |
| LLM | Large Language Model | 生成场景、任务和策略修订的模型 |
| APE | Absolute Pose Error | 位姿轨迹误差 |

## 核心信息

| 项目 | 内容 |
| --- | --- |
| 机构 | 哈尔滨工业大学 |
| 作者 | Zikai Wang、Zhilu Zhang、Zhixiong Ma、Hongzhi Zhang、Hui Li、Wangmeng Zuo |
| 原文 | [arXiv:2612.31059v1](https://arxiv.org/html/2612.31059v1) |

## 为什么重要

单目画面好看，不代表相互遮挡的接触面可操作。若只记成功或失败，也分不清场景、控制与任务定义的问题。

## 核心原理

先从视频初始化可执行世界：三维资产、物理属性、机器人、演示任务和探测任务。用 harness 分别核对视觉一致性、物理有效性及任务约束，依据量化证据修订场景或策略，再复跑。

### 流程总览

```mermaid
flowchart TD
  N0["具身视频"]
  N1["资产和机器人初始建模"]
  N2["演示回放与探测任务"]
  N3["提取视觉物理与任务残差"]
  N4["修订场景或相应策略"]
  N5["独立验分"]
  N0 --> N1 --> N2 --> N3 --> N4 --> N5
```

## 工程实践

插充电器示例中，模拟件高出座面 11 mm 且松夹后倒下；查到代理碰撞开口朝向错位，改碰撞体后插入稳定。可借鉴可追溯的间隙、接触及终止条件检查，而非只测复现帧的相似度。

## 实验与评测

Video2World 上 V2WScore 68.14，世界构建成功 100%，仿真操作成功 58.8%，三种指标口径不同。数字为作者报告，未独立复现。

## 与 Real2Gym 对比

在 V2W-18 的 18 个场景（6 易、12 难）中，论文以相同预算评估仿真操作，ExecWorld 成功率为 72.2%，Real2Gym 为 38.9%。该比较使用按人工精修参考分层选出的小子集。

## 结论

从具身视频建场景后，同时执行演示任务和额外探测任务，以执行证据修正仿真和策略。

- 把位姿误差、碰撞及任务失败拆开展示。
- 探测任务可暴露演示没有覆盖的物理属性。
- 在保持预算和起点一致时比较谁能稳定重建功能，而非只看渲染。

## 局限与风险

对齐功能约束可能以几何尺寸偏差为代价；小子集按人工精修参考分层选取。论文没有据此验证真机部署，V2WScore 也不是概率。

[官方项目页](https://execworld.github.io/)可查看交互场景和反馈；其[代码入口](https://github.com/ExecWorld/execworld)截至 2026-12-22 只有 README 和素材，README 将实现列为待发布。

## 关联页面

- 方法：[生成式世界模型](../methods/generative-world-models.md)、[具身智能体评测](../methods/embodied-agent-benchmarking.md)
- 任务：[机器人操作](../tasks/manipulation.md)
- 对照阅读：[ManiCycle](paper-manicycle.md)、[Res-JEPA](paper-res-jepa.md)

## 参考来源

- [预印本一手资料归档](../../sources/papers/execworld_arxiv_2612_31059.md)

- [官方项目页归档](../../sources/sites/execworld.md)

## 推荐继续阅读

- [原文 PDF（v1）](https://arxiv.org/pdf/2612.31059v1)
