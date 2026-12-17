---
type: entity
project_id: kin-pi
arxiv: "2612.18220"
tags: [paper, humanoid, control]
status: complete
updated: 2026-12-17
original:
  - ../../sources/papers/kin-pi.md
sources:
  - ../../sources/papers/kin-pi.md
related:
  - ../methods/whole-body-motion-tracking.md
  - ../methods/robot-motion-retargeting-workflow.md
  - ./paper-supermimic.md
summary: "人体与机器人参考动作到本体专属目标与阻抗。"
---

# 物理归一化的人形零样本跟踪 | Kin-Π: Physics-Normalized Policies for Zero-Shot Humanoid Control

## 一句话定义

用物理归一化与转轴符号一致的表示，让一个 3.25M 参数控制策略在训练未见的人形机器人之间迁移。

## 英文缩写速查

- **Π**：用质量、长度和重力等构造无量纲变量。
- **PD**：比例微分伺服。

## 为什么重要

这个案例把「人体与机器人参考动作」和「本体专属目标与阻抗」放在同条链路上；两端的数据与验收口径需要分开。

## 核心机制

用物理归一化与转轴符号一致的表示，让一个 3.25M 参数控制策略在训练未见的人形机器人之间迁移。以骨盆为根，把标量关节量乘转轴向量，统一质量、身体尺度和重力单位；分关节拓扑的世界模型提供训练梯度，共享 Transformer 输出目标位置、刚度和阻尼。上线不需要世界模型。

```mermaid
flowchart LR
  N0["人体与机器人参考动作"] --> N1
  N1["物理归一化与拓扑表示"] --> N2
  N2["各拓扑可微动力学"] --> N3
  N3["共享 Transformer"] --> N4
  N4["本体专属目标与阻抗"]
```

## 实验与评测

训练用 40 个参数化人体和 6 台机器人。Unseen-8 的 24 动作套件中，不摔倒完成率 89.6%、严格跟踪 73.4%；去掉转轴符号对称性，两者分别为 67.2%、51.0%。960 Hz 是文中低层伺服口径，不代表策略推理频率。

## 源码运行时序图

不适用。本次未核实可运行的官方实现；上图来自原文公开说明，不表示代码调用关系。

## 工程实践

复验优先锁定输入来源、机器人本体与执行条件，再按上面列出的协议比较。同一案例的平均得分、任务通过率与真机证据不可互换。

## 局限与风险

MuJoCo 中的跨机器人测试不是真机部署；延迟会损害精度，部分轻型或弱力矩本体仍失败，消融为单种子。未核实官方代码或权重。

## 结论

用物理归一化与转轴符号一致的表示，让一个 3.25M 参数控制策略在训练未见的人形机器人之间迁移。

- 复查训练和上线分别保留哪些模块。
- 记录评测分母与适用条件。
- 清楚标注相应代码、权重和公开验证的边界。

## 关联页面

- [全身运动跟踪](../methods/whole-body-motion-tracking.md)
- [机器人重定向工作流](../methods/robot-motion-retargeting-workflow.md)
- [SuperMimic](./paper-supermimic.md)

## 参考来源

- [一手原文及核对记录](../../sources/papers/kin-pi.md)


## 推荐继续阅读

对照原文所列训练流程、对应的实验设置和限制；以官方材料而非本页数值替代验收。
