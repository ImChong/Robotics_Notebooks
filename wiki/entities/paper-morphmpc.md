---
type: entity
project_id: morphmpc
tags: [paper, mpc, contact, dexterity, retargeting, manipulation]
status: complete
updated: 2026-12-10
arxiv: "2612.07741"
summary: "MorphMPC 依目标机器人形态枚举可用接触映射，通过闭环求解评估候选，并以可微接触模型预测控制追踪人类演示的物体运动。"
original: ../../sources/papers/morphmpc.md
sources:
  - ../../sources/papers/morphmpc.md
related:
  - ../methods/model-predictive-control.md
  - ../methods/spider-physics-informed-dexterous-retargeting.md
  - ../tasks/manipulation.md
title: MorphMPC｜用可微接触 MPC 跨本体迁移灵巧操作
---

# MorphMPC: Morphology-Aware Dexterity Transfer Across Embodiments via Differentiable Contact Model Predictive Control｜用可微接触 MPC 跨本体迁移灵巧操作

## 一句话定义

MorphMPC 不先生成一条完整机器人参考轨迹，而是从人类示范重用物体运动与接触意图，选适合目标手的接触对应，再依据实测状态闭环求控制。

## 英文缩写速查

| 缩写 | 英文 | 含义 |
|---|---|---|
| MPC | Model Predictive Control | 每步重解有限时域控制问题 |
| SDF | Signed Distance Function | 估计接触点与物体表面的有符号距离 |
| IK | Inverse Kinematics | 将优化的腕部目标转换为机械臂关节目标 |
| H-adapt / HR-adapt | human / human-and-robot contact adaptation | 只选人手接触或同时选择机器人接触点 |

## 为什么重要

少指手或平行夹爪并不能照搬人类五指动作。对[操作任务](../tasks/manipulation.md)更关键的是物体能否沿目标轨迹移动。MorphMPC 把“用哪里碰”与“接触发生后怎么修正”作为相互关联的优化量。

## 核心机制

- 将人类指尖参考投到物体坐标系，以邻近物体表面推断接触阶段，允许控制时的指尖目标随预测物体位姿变化。
- 外层枚举形态允许的配对，用闭环仿真试跑选取候选。四指和夹爪的机器人接触位置已经固定；少指手还可以调整哪些手指参与，不是所有形态都用同一个搜索空间。
- 内层[模型预测控制](../methods/model-predictive-control.md)把示范物体跟踪、指尖接触与控制代价放进预测窗口。用平滑的显式接触模型求导，每次求解复用局部接触量；执行首步并重新观测，避免把开放环节的误差持续累积。

```mermaid
flowchart LR
  A["物体运动与指尖示范"] --> R["物体系参考与接触阶段"]
  H["目标手结构与控制约束"] --> O["外层枚举与滚动评估"]
  R --> O
  O --> M["内层可微接触 MPC"]
  S["当前物体和机器人状态"] --> M
  M --> U["执行首个控制目标"]
  U --> S
```

## 工程实践

实验从 AprilTag 和 ZED 2i 得到物体位姿，以机械臂和手的反馈初始化每个预测窗口；无有效位姿时不推进。手掌目标要经安装变换和 IK 转为机械臂目标，手指动作在机械臂动作确认后执行。双指配置是在同一 LEAP Hand 上禁用部分手指，不是换两种独立的实体产品。

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 实验与评测

- **仿真**：12 类任务，含四指、少指和 Robotiq 平行夹爪。表 III 的双指 LEAP 条件由固定配对的 75.00% 到双侧自适应的 83.33%；部分位置跟踪误差并未全面优于 OmniRetarget。摘要的约 85 倍比较是含任务策略训练的重定向管线耗时，不是控制频率。
- **真机**：机械臂装 LEAP Hand，4 个物体 × 2 种有效指配置 × 每组 5 次。33/40 对 [SPIDER](../methods/spider-physics-informed-dexterous-retargeting.md) 的 19/40；四指 18/20 对 11/20，双指 15/20 对 8/20。0.39–0.66 秒为单次优化平均的范围，未计通信或真机动作。

## 与其他工作对比

SPIDER 处理基于物理的轨迹重定向；本评测在真机设定下也用新状态重规划，但其接触对应固定且使用采样求解。OmniRetarget 的报告时间含任务策略训练，比的是另一条重定向管线。

## 结论

把接触映射留给目标手的闭环表现决定，可以改善少指配置的示范迁移；共享的是控制问题表达，不是免除机器人与物体建模。

## 局限与风险

依赖物体几何和位姿、机器人动力学及接触定义。枚举随着自由度与候选点增加会变贵；点指尖和光滑接触不能显式覆盖真实接触面、力或法线匹配。没有核实作者发布源码，不将论文流程图称为源码运行时序，也未独立复现实验。

## 关联页面

- [SPIDER](../methods/spider-physics-informed-dexterous-retargeting.md) · [模型预测控制](../methods/model-predictive-control.md)

## 参考来源

- [MorphMPC 作者预印本及出处核对](../../sources/papers/morphmpc.md)

## 继续阅读

- [机器人操作](../tasks/manipulation.md) · [接触隐式多重射击](../methods/dsms-contact-implicit-multiple-shooting.md)
