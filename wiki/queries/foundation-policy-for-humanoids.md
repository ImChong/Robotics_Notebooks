---
type: query
tags: [foundation-policy, humanoid, vla, locomotion, manipulation, loco-manipulation, generalization]
status: complete
updated: 2026-12-22
summary: "判断基础策略在人形任务中负责哪一层，先核对动作表示、控制周期和接触反馈，再测跨场景与跨本体迁移。"
original:
  - ../../sources/papers/rt2_vla_reading_arxiv_2307_15818.md
  - ../../sources/papers/openvla_reading_arxiv_2406_09246.md
  - ../../sources/papers/aloha_act_reading_arxiv_2304_13705_reading_teleop.md
  - ../../sources/papers/diffusion_policy_reading_arxiv_2303_04137.md
  - ../../sources/papers/beyondmimic_reading_arxiv_2508_08241.md
sources:
  - ../../sources/papers/rt2_vla_reading_arxiv_2307_15818.md
  - ../../sources/papers/openvla_reading_arxiv_2406_09246.md
  - ../../sources/papers/aloha_act_reading_arxiv_2304_13705_reading_teleop.md
  - ../../sources/papers/diffusion_policy_reading_arxiv_2303_04137.md
  - ../../sources/papers/beyondmimic_reading_arxiv_2508_08241.md
  - ../../sources/papers/rl_foundation_models.md
related:
  - ../concepts/foundation-policy.md
  - ../methods/vla.md
  - ../tasks/loco-manipulation.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
---

> **Query 产物**：本页由以下问题触发：「人形机器人 foundation policy 现在适合什么，不适合什么？」
> 综合来源：[Foundation Policy](../concepts/foundation-policy.md)、[VLA](../methods/vla.md)、[Loco-Manipulation](../tasks/loco-manipulation.md)、[Manipulation](../tasks/manipulation.md)、[Locomotion](../tasks/locomotion.md)

# 人形机器人（Humanoid）Foundation Policy 与 VLA 适用边界分析

## 一句话定义

把预训练策略迁到人形机器人时，先测它能不能选对物体、给出可执行的动作目标，再单独验证全身平衡与接触控制。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision-Language-Action | 从视觉与指令预测动作 |
| WBC | Whole-Body Control | 协调多关节与接触约束 |
| RL | Reinforcement Learning | 用交互反馈训练策略 |
| DoF | Degree of Freedom | 动作空间的独立维度 |

## 为什么重要

选对杯子、抓牢杯子、拿杯走动分别依赖语义判断、末端控制和全身协调。只看整段任务成功率，很难决定下一批数据应该补语言指令、接触示范还是行走扰动。

## 核心机制

| 任务 | 优先验证 | 建议对照 |
|---|---|---|
| 固定底座、多物体指令 | 能否选对目标并输出正确方向的末端增量 | 相同场景改变指令，再固定指令换背景 |
| 精细插接与双臂协调 | 示范是否覆盖双臂时序和偏差恢复 | 同一批示范比较专用动作块策略与微调模型 |
| 双足行走 | 命令接口、时延与失衡恢复 | 固定速度指令，测跟踪误差与失败次数 |
| 移动操作 | 目标轨迹和支撑变化是否兼容 | 停稳后抓、移动中抓和空手行走分开测试 |

```mermaid
flowchart LR
  X["图像和任务指令"] --> V["策略选择物体及动作目标"]
  V --> A["转换单位、坐标系和控制周期"]
  A --> C["全身控制或已有技能"]
  C --> E["关节执行和接触反馈"]
  E --> C
  E --> X
```

这是便于排错的分层方案。能直接产生关节目标的策略，也要核对输出与实机的动作顺序、归一化和反馈频率。

## 工程实践

1. **先对接口。** RT-2 §3.2 将末端位移、旋转、夹爪和终止信号编码为整数。它的输出不能直接用作双腿的关节命令。
2. **在目标设备计时。** RT-2 §3.3 指出 55B 云端版本约为 1–3 Hz，OpenVLA §3.5 给出 RTX 4090 上约 6 Hz。平台和实现不同，不能据此推导统一的控制频率。实测时分开记录图像采集、推理、传输与执行等待。
3. **做数据量曲线。** OpenVLA §5.2 使用 10–150 条示范做微调，窄任务与多物体指令任务的比较结果不同。固定验证集逐步增加示范，分别看选物准确率、接触成功率和失败恢复率。

## 局限

RT-2 的语义迁移和 OpenVLA 的单臂实验都无法直接证明双足移动操作有效。示范下限、任务成功率与时延预算应针对具体机型、传感器和评测协议报告。

## 参考来源

[RT-2](../../sources/papers/rt2_vla_reading_arxiv_2307_15818.md) · [OpenVLA](../../sources/papers/openvla_reading_arxiv_2406_09246.md) · [双臂 ACT](../../sources/papers/aloha_act_reading_arxiv_2304_13705_reading_teleop.md) · [Diffusion Policy](../../sources/papers/diffusion_policy_reading_arxiv_2303_04137.md) · [全身跟踪与技能组合](../../sources/papers/beyondmimic_reading_arxiv_2508_08241.md)

- [基础策略资料索引](../../sources/papers/rl_foundation_models.md)

## 关联页面

- [Foundation Policy](../concepts/foundation-policy.md) — 技术详解
- [Teacher-Student 多动作 BFM 学习](../methods/teacher-student-multi-skill-bfm.md) — 用特权教师蒸馏多技能可部署策略的 BFM 工程路径
- [VLA](../methods/vla.md) — Vision-Language-Action 模型架构
- [Loco-Manipulation](../tasks/loco-manipulation.md) — foundation policy 的前沿挑战场景
- [Manipulation](../tasks/manipulation.md) — 操作任务与评测
- [Locomotion](../tasks/locomotion.md) — 足式控制与跟踪评测

## 推荐继续阅读

- [运控与操作如何分工](../comparisons/locomotion-rl-vs-manipulation-learning-stack.md)
- [全身控制与移动操作](../tasks/loco-manipulation.md)
