---
type: entity
project_id: dynaflow-plus
arxiv: "2612.22298"
project: https://kdyun0118.github.io/dynaflow-plus/
tags: [paper, humanoid, control]
status: complete
updated: 2026-12-18
original:
  - ../../sources/papers/dynaflow-plus.md
sources:
  - ../../sources/papers/dynaflow-plus.md
related:
  - ../methods/whole-body-motion-tracking.md
  - ../tasks/stair-obstacle-perceptive-locomotion.md
  - ./paper-supermimic.md
summary: "动作参考或稀疏指令到闭环关节控制。"
---

# 统一人形动作生成与跟踪的动力学流匹配 | DynaFlow+: Unifying Humanoid Motion Tracking and Generation via Dynamics-Embedded Flow Matching

## 一句话定义

在流匹配模型里直接生成可执行关节动作，让跟踪和动作生成共享策略。

## 英文缩写速查

- **SR**：按指定终止条件统计的完成率。
- **VR**：虚拟现实接口。

## 为什么重要

这个案例把「动作参考或稀疏指令」和「闭环关节控制」放在同条链路上；两端的数据与验收口径需要分开。

## 核心机制

在流匹配模型里直接生成可执行关节动作，让跟踪和动作生成共享策略。每窗生成 5 步，训练连续推演 4 窗；后续窗口从前窗实际推演的状态开始，配合终端价值估计。难片段重置采样是训练配方之一，不是窗口衔接的消融变量。

```mermaid
flowchart LR
  N0["动作参考或稀疏指令"] --> N1
  N1["流匹配生成 5 步"] --> N2
  N2["可微动力学连续 4 窗"] --> N3
  N3["跨窗梯度与价值估计"] --> N4
  N4["闭环关节控制"]
```

## 实验与评测

表 I：BONES-SEED 抽样 32,446 段仿真，完整法跟踪完成率 99.85%，去掉窗口衔接为 33.90%；去掉价值估计为 97.58%。分布外 LAFAN1 跟踪完成率 67.5%。作者另展示 G1 的六点 VR 遥操迁移，未报告可与上述仿真通过率比较的真机统计。

## 与其他工作对比

在全身运动跟踪（Table I，25% BONES-SEED 与未见 LAFAN1）上，DynaFlow+ 仅用 264 h 语料即在 BONES-SEED 取得 99.85% SR（MPJPE 14.0 mm / G-MPJPE 30.1 mm），优于 SuperMimic（99.81% / 21.0 mm / 138.3 mm）、ProtoMotions（95.61% / 48.5 mm / 508.9 mm）与 TWIST2（91.41% / 108.2 mm / 822.5 mm）；在未见 LAFAN1 上取得 67.5% SR 与最低误差（30.5 mm / 85.2 mm，对比 SuperMimic 65.0% / 36.6 mm / 1551.1 mm）。在 5/3/1 点稀疏关键点条件生成（Table II）上，单阶段 DynaFlow+ 达到 99.85%/99.85%/99.78% SR（G-MPKPE 38.2/35.8/25.2 mm），优于多阶段蒸馏的 MaskedMimic DAgger（99.43%/99.28%/98.20%）与 ScaleBFM-global（99.84%/99.79%/99.64%），无需独立的规划器或跟踪蒸馏阶段。

## 源码运行时序图

不适用。本次未核实可运行的官方实现；上图来自原文公开说明，不表示代码调用关系。

## 工程实践

复验优先锁定输入来源、机器人本体与执行条件，再按上面列出的协议比较。同一案例的平均得分、任务通过率与真机证据不可互换。

## 局限与风险

没有单独量出重置采样贡献。官方项目页代码链接是待发布占位，未核实可运行源码。

## 结论

在流匹配模型里直接生成可执行关节动作，让跟踪和动作生成共享策略。

- 复查训练和上线分别保留哪些模块。
- 记录评测分母与适用条件。
- 清楚标注相应代码、权重和公开验证的边界。

## 关联页面

- [全身运动跟踪](../methods/whole-body-motion-tracking.md)
- [障碍地形](../tasks/stair-obstacle-perceptive-locomotion.md)
- [SuperMimic](./paper-supermimic.md)

## 参考来源

- [项目页核对](../../sources/sites/dynaflow-plus.md)

- [一手原文及核对记录](../../sources/papers/dynaflow-plus.md)
- [作者项目页](https://kdyun0118.github.io/dynaflow-plus/)

## 推荐继续阅读

对照原文所列训练流程、对应的实验设置和限制；以官方材料而非本页数值替代验收。
