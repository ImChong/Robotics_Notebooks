---
type: overview
title: "Humanoid Control Foundation Models · 人形运控基模：训练、调用与纠偏"
tags: [humanoid, whole-body-control, motion-tracking, behavior-foundation-model, loco-manipulation]
status: complete
updated: 2026-12-07
summary: "拆解人形运控基模的底层训练、上层调用接口和纠偏时机。区分权重复用、训练配方复用与固定控制接口的评测。"
related:
  - ./humanoid-motion-cerebellum-technology-map.md
  - ./bfm-41-papers-technology-map.md
  - ../concepts/behavior-foundation-model.md
  - ../methods/whole-body-motion-tracking.md
  - ../methods/teacher-student-multi-skill-bfm.md
original:
  - ../../sources/blogs/wechat_embodied_ai_lab_whole_body_control_foundations_2026_12_07.md
sources:
  - ../../sources/blogs/wechat_embodied_ai_lab_whole_body_control_foundations_2026_12_07.md
---

# Humanoid Control Foundation Models · 人形运控基模：训练、调用与纠偏

## 一句话定义

人形运控基模是**根据本体反馈闭环控制全身、且同一套权重能跨动作或任务复用**的控制底座。这里采用原文的工作定义，不将所有全身控制器都称为基模。

## 英文缩写速查

| 缩写 | 英文全称 | 本文含义 |
|---|---|---|
| WBC | Whole-Body Control | 协调躯干与四肢的支撑、姿态和操作 |
| BFM | Behavior Foundation Model | 接收目标或行为潜码等条件的行为底座 |
| VLA | Vision–Language–Action | 将视觉和语言任务转换为动作或控制条件 |
| WAM | World Action Model | 联合建模未来状态与动作的一类模型 |

## 为什么重要

**底层学过什么**与**上层传给它什么**是两个问题。换了语言模型或规划器，不自动意味着机器人更能承重或更会恢复。[Helix 02](../entities/helix-02.md) 的洗碗机演示展示了分层控制如何串起行走、操作与平衡，但不是对一般工况的可靠性测量。

## 核心原理

### 底层怎么练

| 训练思路 | 例证 | 核对重点 |
|---|---|---|
| 跟踪大量参考 | [SONIC](../entities/nvidia-sonic.md) 和 [Holosoma-Tracker](../entities/paper-holosoma-tracker.md) 提供跟踪接口；[SuperMimic](../entities/paper-supermimic.md) 用可微动力学训练，[Thor2](../entities/paper-thor2.md) 引入力条件 | 不只对齐关节角，还要看接触、负载和参考的动力学可行性 |
| 从互动学行为表征 | [BFM-Zero](../entities/paper-bfm-zero.md) 将多种目标映射到共享潜空间；[I-BFM](../entities/paper-i-bfm.md)、[P-BFM](../entities/paper-p-bfm.md) 分别扩展物体交互和地形条件 | 新目标、奖励是否落在表征能够表达的范围 |
| 整合任务空间技能 | [HANDOFF](../entities/paper-motion-cerebellum-handoff.md) 用三类教师蒸馏单个多专家控制器；[METATRON](../entities/paper-metatron-promptable-whole-body-execution.md) 用技能层给冻结底座组装提示 | 能否用同一检查点完成切换和恢复 |

### 上层怎么调用

| 接口 | 上层交付，底层补全 | 已有详情 |
|---|---|---|
| 密集全身参考 | 上层持续给出姿态轨迹；底层跟踪并维持支撑和平衡 | [HoloMotion-2](../entities/paper-holomotion-2.md)、[MotionRelay](../entities/paper-motionrelay.md) |
| 紧凑动作编码 | 上层输出约定的运动潜码或词元；底层结合本体状态解码，手指可走独立通道 | [MotionWAM](../entities/paper-motionwam-humanoid-loco-manipulation-wam.md)、[SomaWAM](../entities/paper-somawam.md)、[SuperGPC](../entities/supergpc.md) |
| 关键点与接触条件 | 上层给局部轨迹、点位或接触条件；底层补全步态与过渡 | [OmniContact](../entities/paper-omnicontact-humanoid-loco-manipulation.md)、[HoloMotion-2](../entities/paper-holomotion-2.md) |

```mermaid
flowchart LR
    T["训练：跟踪、行为表征或技能蒸馏"] --> C["闭环全身控制器"]
    P["感知与任务规划"] --> I{"上层接口"}
    I --> X["密集参考"]
    I --> Y["运动潜码"]
    I --> Z["关键点与接触目标"]
    X --> G["可选：下发前筛选"]
    Y --> G
    Z --> G
    G --> C
    C --> R["机器人与环境"]
    R -->|"本体反馈"| C
    R -.->|"可选：运行时纠偏"| P
```

### 纠偏放在哪里

- **发令前**：用仿真或预测模型比较候选。预测通过不等于真机成功。
- **执行中**：用实测偏差修正输入目标，如 [TTCO](../entities/paper-ttco-test-time-compute-humanoid-bfm.md) 在运行时优化指令。底层权重冻结不等于没有额外计算。
- **训练期**：[DiffGR00T](../entities/paper-diffgroot.md) 用可微推演的执行损失训练上层动作头。这不能算作真机在线避险机制。

## 工程实践

1. **写清接口契约**：定义坐标系、单位、参考频率、指令有效期以及手指通道；单独验证超时、重新接管和恢复。
2. **验证同一检查点**：固定底层权重，在多种任务、初始姿态、接触或扰动条件下检验闭环表现，披露上层和底层是否单独微调。
3. **拆开评估上下层**：固定底层比较上层，可参考 [HUMANO](../entities/paper-humano-benchmark.md) 的 SONIC 接口；评价底层则先输入等价的参考命令，再分别测跟踪、失稳、恢复和时延。

## 局限

- 各项目没有统一训练预算或测试集。仿真统计、定性真机演示和多次真机试验应分别记录，不能排成同一张榜。
- 一个检查点可以包含多个专家；反过来，复用训练管线但为不同动作单独训练权重，不等于复用一个底层模型。[ZEST](../entities/paper-zest.md) 和 [ContactMimic](../entities/paper-contactmimic.md) 是文章用来说明差别的专项对照。
- 跨本体运动映射、后果预测及固定评测接口可以辅助底层控制，但不等于本身闭环控制了机器人全身。

## 关联页面

- [运动小脑技术地图](./humanoid-motion-cerebellum-technology-map.md)：从九类研究问题定位项目；本篇聚焦训练、调用和纠偏。
- [BFM 41 篇技术地图](./bfm-41-papers-technology-map.md)：继续查行为表征与分层控制。
- [全身动作跟踪](../methods/whole-body-motion-tracking.md) 与 [多技能教师蒸馏](../methods/teacher-student-multi-skill-bfm.md)：深入底层训练。

## 参考来源

- [具身智能研究室原文与关键例证的一手来源归档](../../sources/blogs/wechat_embodied_ai_lab_whole_body_control_foundations_2026_12_07.md)

## 推荐继续阅读

先比较 [Holosoma-Tracker](../entities/paper-holosoma-tracker.md) 的局部与世界坐标参考，再看 [HANDOFF](../entities/paper-motion-cerebellum-handoff.md) 的任务空间命令，最后用 [HUMANO](../entities/paper-humano-benchmark.md) 区分上层的评测成绩和底层执行能力。
