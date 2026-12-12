---
type: entity
tags: ["paper", "loco-manipulation", "vision", "legged", "hmi-papers"]
status: complete
updated: 2026-12-12
arxiv: "2403.16967"
venue: "CoRL · 2024"
summary: "VBC（HMI P043）：特权高层先学任务目标再蒸馏为视觉策略，低层全身控制执行基座与手臂命令，明确感知规划与身体控制分工。"
related:
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - ./paper-deep-whole-body-control-loco-manip.md
  - ../tasks/loco-manipulation.md
  - ../concepts/privileged-training.md
  - ../concepts/whole-body-control.md
  - ../entities/humanoid-motion-intelligence.md
code: https://github.com/Ericonaldo/visual_wholebody
original:
  - ../../sources/papers/liu-visual-whole-body-2403-16967v5.md
sources:
  - ../../sources/papers/liu-visual-whole-body-2403-16967v5.md
  - ../../sources/papers/hmi_p043_visual-whole-body-control-vbc.md
  - ../../sources/repos/humanoid-motion-intelligence.md
---

# 四足移动操作的视觉全身控制 / Visual Whole-Body Control for Legged Loco-Manipulation

## 一句话定义

在 Unitree B1 加 Z1 机械臂上，用视觉学生在上层出末端与底座指令，再由可复用的腿部策略和手臂逆运动学协调全身抓取。

## 英文缩写速查

| 缩写 | 英文全称 | 在本文中的作用 |
| --- | --- | --- |
| VBC | Visual Whole-Body Control | 视觉高层与全身低层的组合 |
| IK | Inverse Kinematics | 给手臂换算关节目标 |
| DAgger | Dataset Aggregation | 在学生访问到的状态上查询教师并继续蒸馏 |
| RGB-D | Red–Green–Blue and Depth | 真机头部和腕部摄像头模态 |

## 为什么重要

四足可以移动、改变机身高度和姿态，从而让手臂够到更多位置。VBC 将「从视觉判断如何抓」与「满足末端和底座命令」拆开，避免直接在高维视觉和全关节动作上端到端探索。

## 核心原理

1. §3.1：低层以采样的末端目标、底座速度等训练；策略输出 12 个腿部角度目标，后接 PD。Z1 手臂并不由同一个策略直接预测六个关节角，而由雅可比伪逆 IK 实现末端位姿控制。
2. §3.2.1：固定低层，上层强化学习教师读取仿真物体的位姿与预训练点云形状特征。教师输出末端位姿增量、底座速度及夹爪开合。
3. §3.2.2：视觉学生改用分割后的深度、掩码和本体状态，使用 DAgger 蒸馏，不需要真机物体位姿真值。真机每次重置后需要人工先标目标，再由 TrackingSAM 跟踪。

```mermaid
flowchart LR
    L["仿真训练低层目标跟踪"] --> F["冻结低层"]
    O["物体真值与形状特征"] --> T["上层强化学习教师"]
    F --> T
    T --> D["DAgger 蒸馏"]
    V["分割深度与本体状态"] --> D
    D --> C["末端增量、底座速度、夹爪命令"]
    C --> K["腿部策略与手臂 IK"]
```

## 工程实践

附录 G 真机高层总体约 6–8 Hz、低层固定 50 Hz；表 5 的上层模型推理约 3 ms 不含感知全链和设备间 HTTP，不能作端到端周期。README 中高层只提供多物体抓取任务，配置须指定低层检查点，视觉蒸馏还须指定教师检查点。

### 源码运行时序图

[官方固定提交](https://github.com/Ericonaldo/visual_wholebody/tree/869104c31953718f30ad20675e5291fcb5c5ea23) 中的仿真蒸馏路径，不是论文真机多进程时序。

```mermaid
sequenceDiagram
    participant E as train_multi_bc_deter.py
    participant D as DAggerTrainer
    participant V as B1Z1PickMulti
    participant L as 冻结低层及 Isaac Gym
    E->>E: 构造环境并加载教师与低层
    E->>D: 构造学生和教师，开始训练
    D->>V: 在采样状态取教师动作，推动环境
    V->>L: 由高层动作产生目标并运行低层子步
    L-->>V: 刷新状态，并按延迟设置抓取视觉观测
    V-->>D: 返回新观测与终止标志
    D->>D: 用教师监督更新学生
```

## 实验评测与对比

- 仿真表 1：视觉学生对长盒的成功率为 **0.42 ± 0.12**，浮动底座学生 **0.06 ± 0.02**；表中每件物体 3 个种子合计超过 300 回合。不是同一结果在真机重测。
- 真机图 7：14 个物体、三个放置高度，各组合 5 次重置；每次重置允许最多 5 次连续抓取（四次重试）。成功是物体被抬离放置面超过 0.1 m。对照在靠近目标时有人工遥操作，不能把累计重试曲线写作单次抓取准确率。

## 局限与风险

失败包括遮挡或视角变化导致跟踪失败、反光物体深度误差、夹爪推开物体、模块误差累积。论文的「自主」指初始化标注之后执行，不包含开放场景自主找目标。

## 结论

VBC 的可复用边界是低层目标跟踪；上层仍针对多物体拾取训练。对比时应分别记账目标初始化、单次成功、带重试成功和感知延迟。

## 关联页面

- [移动操作](../tasks/loco-manipulation.md) · [机器人操作](../tasks/manipulation.md) · [模仿学习](../methods/imitation-learning.md)
- [Deep Whole-Body Control](./paper-deep-whole-body-control-loco-manip.md) · [全身控制](../concepts/whole-body-control.md)

## 参考来源

- [原文与代码归档](../../sources/papers/liu-visual-whole-body-2403-16967v5.md)
- [HMI P043 策展笔记](../../sources/papers/hmi_p043_visual-whole-body-control-vbc.md)

## 推荐继续阅读

先看图 3 区分教师和学生，再对照 §4.2 与附录 G 核对人工标注和延迟的边界。
