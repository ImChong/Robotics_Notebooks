---
type: entity
project_id: motionrelay
title_en: "MotionRelay: Real-Time Generation and Continuous Execution of Long-Horizon Humanoid Motions"
status: complete
updated: 2026-12-07
arxiv: "2612.05191"
venue: "arXiv"
tags: [paper, humanoid, motion-generation, motion-tracking, ucas, ict, noetix]
summary: "异步生成动作片段并与全身跟踪的执行时间线对齐，用不可更改的前缀和局部融合保持动作连续。"
original:
  - ../../sources/papers/motionrelay_arxiv_2612_05191.md
sources:
  - ../../sources/papers/motionrelay_arxiv_2612_05191.md
related:
  - ../methods/whole-body-motion-tracking.md
  - ../methods/diffusion-motion-generation.md
  - mimiclite.md
---

# MotionRelay：实时生成并持续执行长时程人形动作

**MotionRelay: Real-Time Generation and Continuous Execution of Long-Horizon Humanoid Motions** · Yuwei Gui 等 · 中国科学院计算技术研究所、中国科学院大学、松延动力

## 一句话定义

MotionRelay 一边跟踪缓存里的动作，一边为文本或音乐生成下一段参考，只在不影响已经承诺执行的前缀时更新未来动作。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| EAR | Execution-Aligned Relay | 按控制执行进度对齐并提交参考片段 |
| CAG | Continuation-Aware Generation | 训练时模拟不同长度的旧前缀和有误差的预测历史 |
| TGD | Trajectory-Guided Distillation | 同时监督学生流积分的终点与中间轨迹 |
| MPJPE | Mean Per-Joint Position Error | 本文用世界坐标的 G1 身体链接位置估算跟踪误差 |

## 为什么重要

把逐段生成接到全身跟踪控制器并不自动等于连续运动。即便新片段本身合理，如果它隐含的起始时刻已被执行线程越过，直接换入仍会造成根速度跃变。MotionRelay 的关键是让生成服从机器人真正走到的时间点，而不只是缩短网络推理。

## 核心机制与方法：执行对齐、续接训练与四步蒸馏

论文设定 50 Hz，生成 250 帧参考（5 秒）。EAR 从运行缓存预留承诺前缀（30 帧），由该前缀约束生成；返回时以实际经过的控制帧对齐并丢弃已过去的帧，要求生成延迟不超过承诺窗口，再在局部 12 帧窗口融合未承诺的后缀。CAG 训练时随机化已知前缀长度，混用真值与模型生成的历史以减缓续接误差；TGD 从 50 步教师蒸馏 4 步学生，约束终点，也对齐插值的中间积分状态。

```mermaid
flowchart LR
  C["文本指令或音乐"] --> G["四步生成器"]
  B["参考缓存与执行索引"] --> A["延迟对齐与锁定承诺前缀"]
  A --> G
  G --> M["时间对齐与局部融合"]
  M --> B
  B --> T["全身参考跟踪"]
  T --> H["模拟器或 Unitree G1"]
  T -->|"推进执行索引"| B
```

## 评测与对比

- **图表 1，仿真异步消融。** 相同生成器与跟踪器，文本任务参考更新边界的根速度跳变从朴素异步的 1.807 降到 0.107 m/s，音乐从 2.173 降到 0.159 m/s；本文口径计算的是参考边界，不是电机实测冲击。
- **表 3，生成计算。** 文本 50 步教师 0.8276 s 对 4 步学生 0.1170 s；音乐 2.4365 s 对 0.1913 s。不是整套系统的端到端响应时延。
- **图 4，真机。** 外部计算机运行生成器，G1 机载运行跟踪策略。展示在线文本动作、走转组合及两段各约一分钟的音乐全身动作；未提供多硬件平台或大样本真机成功率。

## 结论

MotionRelay 的工程价值是管理生成和执行之间的时间契约，不能把顺滑的参考轨迹等同于平衡与硬件安全。

- 记录每段请求时刻、提交时刻和残余缓冲余量，分别看网络、生成和跟踪时延。
- 在同一跟踪器下比较朴素异步、前缀约束与局部融合，同时报告参考边界和实际关节响应。
- 换本体前单独复核关节限制、参考重定向和跟踪性能，先做仿真再评估上机。

## 工程实践

附录表 S2 给出物理 G1 的请求至响应平均时间：文本 0.1109 s、音乐 0.1637 s；它包括通信与调度，但不等于远端指令到执行完成。报告中的 30 帧承诺时长为 0.6 s；附录记载超时会切换到操纵杆行走策略，且这些演示未遇到超时。该回退未提供可外推的故障覆盖验证。正文 §4 使用 MimicLite 做跟踪实验，附录 D 的机载策略引用指向 SONIC，不能据此断定两者使用同一检查点。

## 局限与风险

真机评估仅覆盖 G1 定性演示；异步对齐处理的是参考切换，不能视为标准化的防跌倒或整机安全机制。截至 2026-12-07 未核实对应的生成器、调度器或完整权重公开。

## 源码运行时序图

不适用：公开的 [MimicLite](mimiclite.md) 仅对应论文使用的下游跟踪器，不能替代该方法的生成与执行接力实现。

## 关联页面

- [全身运动跟踪](../methods/whole-body-motion-tracking.md)：互换上层参考之前需保持跟踪接口、频率与状态定义一致。
- [扩散运动生成](../methods/diffusion-motion-generation.md)：对照流匹配生成、历史条件和推理步数。
- [MimicLite](mimiclite.md)：正文实验所列的跟踪器；独立项目，不是生成器。

## 参考来源

- [原文归档](../../sources/papers/motionrelay_arxiv_2612_05191.md) · [arXiv v1 全文](https://arxiv.org/html/2612.05191v1)

## 推荐继续阅读

从表 1 的同跟踪器消融开始，再对照[全身运动跟踪](../methods/whole-body-motion-tracking.md)的参考输入和执行边界。
