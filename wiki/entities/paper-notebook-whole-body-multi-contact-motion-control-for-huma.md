---
type: entity
tags: [paper, humanoid-paper-notebooks, paper-notebook-planned]
status: complete
updated: 2026-12-10
arxiv: "2505.19580"
summary: "Whole-body Multi-contact Motion Control for Humanoid Robots Based on Distributed Tactile Sensors：列入 Paper Notebooks PROGRESS.md 待深读清单；深读笔记完成后补成完整摘要。"
original: ../../sources/papers/humanoid_pnb_whole-body-multi-contact-motion-control-for-huma.md
sources:
  - ../../sources/papers/humanoid_pnb_whole-body-multi-contact-motion-control-for-huma.md
related:
  - ../overview/paper-notebook-category-14-human-motion.md
  - ../overview/humanoid-paper-notebooks-index.md
---

# Whole-body Multi-contact Motion Control for Humanoid Robots Based on Distributed Tactile Sensors

**Whole-body Multi-contact Motion Control for Humanoid Robots Based on Distributed Tactile Sensors** 已列入 [Robot Learning Paper Notebooks](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html) 的 **PROGRESS.md 待深读** 清单（分类：14_Human_Motion）。本页 **还没有深读笔记**：只给出这篇论文的分类位置与原文入口，方法细节与数据请直接看原文。

## 一句话定义

Whole-body Multi-contact Motion Control for Humanoid Robots Based on Distributed Tactile Sensors 的人形机器人学习论文条目，当前处于 Paper Notebooks 阅读进度（待深读）阶段。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制基础设施 |
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |

## 为什么重要

- 这篇已排进 Paper Notebooks 的待读清单，可以从 [机器人学习论文笔记总索引](../overview/humanoid-paper-notebooks-index.md) 与分类页找到同一批工作。
- 在笔记写出来之前，这里只保留分类位置与原文入口；方法流程见「流程总览」（依据论文方法部分），不给实验结论。

## 流程总览

```mermaid
flowchart TD
    SEQ["目标接触序列（人工或全局规划器给定）"]
    TAC["分布式触觉传感器：接触区域 + 接触力"]
    MPC["质心 MPC（DDP）：规划接触力尺度 λ 与质心状态"]
    STAB["质心稳定：PD 修正合力旋量 Δw"]
    IMU["IMU + EKF + 机器人模型：估计实际质心状态"]
    DIST["旋量分配（QP）：期望合力旋量 → 各接触区域期望旋量"]
    DAMP["阻尼控制：期望旋量 vs 触觉测得旋量 → 柔顺位姿"]
    IK["加速度级全身逆运动学 IK"]
    JOINT["关节指令（位置控制机器人）"]
    SEQ --> MPC
    TAC -->|"在线更新接触多边形"| MPC
    TAC -->|"更新接触多边形"| DIST
    MPC --> STAB
    IMU --> STAB
    STAB --> DIST
    DIST --> DAMP
    TAC -->|"测得接触旋量"| DAMP
    MPC -->|"CoM、基座姿态指令"| IK
    DAMP -->|"接触区域位姿"| IK
    IK --> JOINT
```

图依据：论文 §II、§III-A–D、§IV-A–C、§V-A（Fig.1）。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 分类 | 14_Human_Motion |
| 深读状态 | 待撰写（[PROGRESS.md](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)） |
| 计划文件夹 | `papers/14_Human_Motion/whole-body-multi-contact-motion-control-for-huma` |
| arXiv | <https://arxiv.org/abs/2505.19580> |

## 实验与评测

- 深读笔记尚未完成；量化 benchmark、消融与实机指标待笔记撰写后补充。

## 结论

**本页是一个待读条目：题名把这条工作定位为「靠分布式触觉传感支撑人形全身多接触运动控制」，即让身体各处的接触都成为可测量、可利用的支撑，而非只依赖足底；但深读笔记未撰写，实现与效果无从核实。**

- 从题名可确定的定位是 **分布式触觉传感 → 全身多接触运动控制**，属于硬件传感与控制耦合的路线，而非纯策略学习。
- 当前处于 PROGRESS.md **待深读** 阶段，传感器布置、控制器形式与实机指标均缺失。
- 检索时需注意：本页在笔记站被归入 **14_Human_Motion** 而非 WBC 分类，按分类页查找可能遗漏，建议同时从总索引进入。

## 与其他工作对比

- 与 [paper-notebook-category-14-human-motion](../overview/paper-notebook-category-14-human-motion.md)、[humanoid-paper-notebooks-index](../overview/humanoid-paper-notebooks-index.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- 分类页：[paper-notebook-category-14-human-motion](../overview/paper-notebook-category-14-human-motion.md)
- 总索引：[humanoid-paper-notebooks-index.md](../overview/humanoid-paper-notebooks-index.md)

## 关联页面

- [模型预测控制](../methods/model-predictive-control.md)：了解滚动时域决策。
- [轨迹优化](../methods/trajectory-optimization.md)：对照运动约束与轨迹求解。

## 参考来源

- [humanoid_pnb_whole-body-multi-contact-motion-control-for-huma.md](../../sources/papers/humanoid_pnb_whole-body-multi-contact-motion-control-for-huma.md)
- [Robot Learning Paper Notebooks · PROGRESS.md](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)
- 论文：<https://arxiv.org/abs/2505.19580>
- [arXiv PDF](https://arxiv.org/pdf/2505.19580)：已通读方法部分（实验与附录以略读为准）：§I 相关工作与贡献、§II–§IV（方法）、§V-A 实现（仿真与真机实验略读）

## 推荐继续阅读

- [Paper Notebooks 阅读进度（PROGRESS.md）](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)
