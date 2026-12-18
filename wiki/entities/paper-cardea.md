---
type: entity
status: complete
project_id: paper-cardea
updated: 2026-12-18
arxiv: 2612.27229
venue: arXiv
tags: [paper, robotics, manipulation]
summary: "门控调整动作 token 对想象未来的注意力，不修改未来帧。先训练两个端点，再冻结主体，用任务成功训练轻量门控。"
sources:
  - ../../sources/papers/paper-cardea.md
original:
  - ../../sources/papers/paper-cardea.md
related:
  - ../methods/diffusion-policy.md
  - ../methods/generative-world-models.md
  - ../tasks/manipulation.md
---

# Cardea：按状态调节对未来画面的依赖 | Learning How Much Robot Policies Should Rely on Imagination

## 一句话定义

门控调整动作 token 对想象未来的注意力，不修改未来帧。先训练两个端点，再冻结主体，用任务成功训练轻量门控。

## 英文缩写速查

| 缩写 | 含义 | 阅读提示 |
| --- | --- | --- |
| WAM | 世界动作模型 | 此处动作可读取预测的未来 |

## 为什么重要

任务不同、同一任务状态也不同，是否需要未来想象可以作为单独的可测选择。

## 核心机制与方法

```mermaid
flowchart LR
    A["观测与想象未来"] --> B["按状态调节动作注意力"]
    B --> C["生成动作块"]
```

## 工程实践与评测

团队：University of Massachusetts Amherst，Xiuyu Yang 等。RoboTwin 2.0 七个困难任务每项 100 个留出场景，动态门控平均 63.8%，最佳端点 59.7%，三固定门值 oracle 61.3%。真机作者报告 45% 对 25% 和 30%。

v1 §5.6、表 8 给出的真机平台是双臂 RealMan，任务为 Adapter Packing；Cardea 9/20、无视频端点 5/20、联合建模端点 6/20，Fast-WAM 5/20。策略先在重建仿真中训练，此处只有一个真机任务。[仓库固定快照](https://github.com/UMass-Embodied-AGI/Cardea/tree/0164c5928edd88e53b1a9a0f584fe3fa6e82)只有 README、图片和 LICENSE，未见模型实现。

## 局限与对比边界

门控权重不是物理安全保证；论文标注代码和模型待发布。


## 关联

- [相关方法](../methods/diffusion-policy.md) · [操作任务](../tasks/manipulation.md)

## 参考来源

- [一手资料归档](../../sources/papers/paper-cardea.md)

## 结论与继续阅读

优先在原文对照方法图、主结果表和对应实验条件。 本条未验证可运行实现。
