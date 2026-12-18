---
type: entity
status: complete
project_id: paper-monocatch
updated: 2026-12-18
arxiv: 2612.26945
venue: arXiv
tags: [paper, robotics, manipulation]
summary: "固定 RGB 相机的前几帧配合深度先验和重力轨迹拟合预测拦截；手掌沿来物方向缓冲，手部策略按手臂动作时序闭指。"
sources:
  - ../../sources/papers/paper-monocatch.md
original:
  - ../../sources/papers/paper-monocatch.md
related:
  - ../methods/imitation-learning.md
  - ../methods/generative-world-models.md
  - ../tasks/manipulation.md
---

# MonoCatch：单目视觉下的灵巧手接抛物 | Learning to Intercept and Secure Thrown Objects with a Dexterous Hand

## 一句话定义

固定 RGB 相机的前几帧配合深度先验和重力轨迹拟合预测拦截；手掌沿来物方向缓冲，手部策略按手臂动作时序闭指。

## 英文缩写速查

| 缩写 | 含义 | 阅读提示 |
| --- | --- | --- |
| RGB | 红绿蓝图像 | 固定单目相机的输入 |

## 为什么重要

拦截位置对了也可能因反弹掉落，因此应把接触、接稳与投出分开验收。

## 核心机制与方法

```mermaid
flowchart LR
    A["单相机早期观测"] --> B["拦截预测与手臂缓冲"]
    B --> C["闭指抓稳并检验保持"]
```

## 工程实践与评测

团队：香港科技大学（广州）、BrainCo 等。仿真十种未见物体平均接住率 79.55%；真机 12 种物体 120 试验接住 88 次，其中接住并投篮完成 78 次。

## 局限与对比边界

真机迁移前做过关节动力学、接触和视觉延迟系统辨识。接住与接住后投篮是两个不同的成功指标。


## 关联

- [相关方法](../methods/imitation-learning.md) · [操作任务](../tasks/manipulation.md)

## 参考来源

- [一手资料归档](../../sources/papers/paper-monocatch.md)

## 结论与继续阅读

优先在原文对照方法图、主结果表和对应实验条件。 本条未验证可运行实现。
