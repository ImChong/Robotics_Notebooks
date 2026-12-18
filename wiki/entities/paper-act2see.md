---
type: entity
status: complete
project_id: paper-act2see
updated: 2026-12-18
arxiv: 2612.27082
venue: arXiv
tags: [paper, robotics, manipulation]
summary: "用 RGB-D 和工具中心点轨迹估计关节，把几何与轴参数写入 URDF；任务进度与交互结果另存，规划器据此选择试探、执行或结束。"
sources:
  - ../../sources/papers/paper-act2see.md
original:
  - ../../sources/papers/paper-act2see.md
related:
  - ../methods/agentic-manipulation-policies.md
  - ../methods/agent-planning-feedback.md
  - ../tasks/manipulation.md
---

# Act2See：主动探测与结构化关节记忆 | Act to See: Evolving Articulated Memory for Vision-Language Manipulation

## 一句话定义

用 RGB-D 和工具中心点轨迹估计关节，把几何与轴参数写入 URDF；任务进度与交互结果另存，规划器据此选择试探、执行或结束。

## 英文缩写速查

| 缩写 | 含义 | 阅读提示 |
| --- | --- | --- |
| URDF | 统一机器人描述格式 | 此处用于显式记录被操作物体的关节模型 |

## 为什么重要

门轴方向不能始终靠看出来，真实试探的结果需要在后续步骤中可复用。

## 核心机制与方法

```mermaid
flowchart LR
    A["当前 RGB-D 与任务"] --> B["试探并更新 URDF"]
    B --> C["选择下一步操作"]
```

## 工程实践与评测

团队：MIT、Harvard、香港科技大学、TU Eindhoven、Cambridge、Caltech 等。作者在固定真机布置，用定性视觉判据报告抽屉 5/5、门 4/5。带有关节先验及关闭记忆的演示用于分析机制，并非大规模统计。

## 局限与对比边界

圆把手可能打滑，改变物体和环境的泛化不能由这些结果推出。


## 关联

- [相关方法](../methods/agentic-manipulation-policies.md) · [操作任务](../tasks/manipulation.md)

## 参考来源

- [一手资料归档](../../sources/papers/paper-act2see.md)

## 结论与继续阅读

优先在原文对照方法图、主结果表和对应实验条件。 本条未验证可运行实现。
