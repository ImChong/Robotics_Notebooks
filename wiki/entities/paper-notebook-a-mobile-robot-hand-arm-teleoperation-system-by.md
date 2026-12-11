---
type: entity
tags: [paper, humanoid-paper-notebooks, paper-notebook-planned]
status: complete
updated: 2026-12-10
arxiv: "2003.05212"
venue: "IROS 2020"
summary: "A Mobile Robot Hand-Arm Teleoperation System by Vision and IMU：列入 Paper Notebooks PROGRESS.md 待深读清单；深读笔记完成后补成完整摘要。"
original: ../../sources/papers/humanoid_pnb_a-mobile-robot-hand-arm-teleoperation-system-by.md
sources:
  - ../../sources/papers/humanoid_pnb_a-mobile-robot-hand-arm-teleoperation-system-by.md
related:
  - ../overview/paper-notebook-category-07-teleoperation.md
  - ../overview/humanoid-paper-notebooks-index.md
---

# A Mobile Robot Hand-Arm Teleoperation System by Vision and IMU

**[A Mobile Robot Hand-Arm Teleoperation System by Vision and IMU](https://arxiv.org/pdf/2003.05212)** 已列入 [Robot Learning Paper Notebooks](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html) 的 **PROGRESS.md 待深读** 清单（分类：07_Teleoperation）。本页 **还没有深读笔记**：只给出这篇论文的分类位置与原文入口，方法细节与数据请直接看原文。

## 一句话定义

A Mobile Robot Hand-Arm Teleoperation System by Vision and IMU 的人形机器人学习论文条目，当前处于 Paper Notebooks 阅读进度（待深读）阶段。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制基础设施 |
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |

## 为什么重要

- 这篇已排进 Paper Notebooks 的待读清单，可以从 [机器人学习论文笔记总索引](../overview/humanoid-paper-notebooks-index.md) 与分类页找到同一批工作。
- 在笔记写出来之前，这里只保留分类位置、原文入口与上方「流程总览」（依据论文方法部分），不给实验结论。

## 流程总览

```mermaid
flowchart TD
  CAM["前臂相机支架上的深度相机<br/>人手深度图 I_H"] --> STN["Preprocess：空间变换网络 STN"]
  STN --> ENC["Encoder：卷积 + 残差块"]
  ENC --> EMB["Embedding Module (全连接) → 姿态特征 Z_pose"]
  EMB --> DEC["Decoder → 重建机器人手深度图 I_R^"]
  DEC --> JM["Joint Module：3 层全连接 → 19 维 Shadow hand 关节角 J_hand"]
  DEC --> LR["L_recon：关键点加权 L2"]
  JM --> LJ["L_joint：MSE"]
  JM --> HAND["PR2 右臂上的 Shadow hand"]
  IMU["Perception Neuron：3 个 IMU<br/>（手掌、上臂、前臂）"] --> WP["结合连杆长度计算机器人腕部位姿"]
  WP --> IK["BioIK 求臂关节角"]
  IK --> VEL["关节角速度 = 前馈差分 + 反馈差分"]
  VEL --> ARM["PR2 机械臂"]
```

图依据：论文 §III–§V（Fig. 1、Fig. 2、§V 手臂遥操作）。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 分类 | 07_Teleoperation |
| 深读状态 | 待撰写（[PROGRESS.md](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)） |
| 计划文件夹 | `papers/07_Teleoperation/a-mobile-robot-hand-arm-teleoperation-system-by` |

## 实验与评测

- 深读笔记尚未完成；量化 benchmark、消融与实机指标待笔记撰写后补充。

## 结论

**本页当前是一条待读记录，而不是对这篇论文的归纳——它记录的是「这篇该读、归在哪一类、还没读」。**

- 页面能给出的确定信息只有三项：分类为 07_Teleoperation、深读状态为待撰写、计划文件夹路径已预留。
- 论文方法流程见「流程总览」；量化 benchmark 与实机结论 **本页均未涵盖**，不要把这里的任何表述当作对该工作的评价。
- 它的作用是让你能从 [机器人学习论文笔记总索引](../overview/humanoid-paper-notebooks-index.md) 与分类页找到它到该实体；深读笔记完成后本页应链向笔记站并补成完整摘要。

## 与其他工作对比

- 与 [paper-notebook-category-07-teleoperation](../overview/paper-notebook-category-07-teleoperation.md)、[humanoid-paper-notebooks-index](../overview/humanoid-paper-notebooks-index.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- [机器人操作](../tasks/manipulation.md) — 延伸阅读，对照机器人操作任务。
- [遥操作](../tasks/teleoperation.md) — 延伸阅读，了解操作员与机器人之间的控制接口。

## 关联页面

- 分类页：[paper-notebook-category-07-teleoperation](../overview/paper-notebook-category-07-teleoperation.md)
- 总索引：[humanoid-paper-notebooks-index.md](../overview/humanoid-paper-notebooks-index.md)

## 参考来源

- [humanoid_pnb_a-mobile-robot-hand-arm-teleoperation-system-by.md](../../sources/papers/humanoid_pnb_a-mobile-robot-hand-arm-teleoperation-system-by.md)
- [Robot Learning Paper Notebooks · PROGRESS.md](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)
- [arXiv PDF](https://arxiv.org/pdf/2003.05212)：已通读方法部分（实验与附录以略读为准）：摘要、§I 引言、§III 问题定义、§IV Transteleop、§V 手臂遥操作系统（§VI 网络评测、§VII 操作实验略读未细读）

## 推荐继续阅读

- [Paper Notebooks 阅读进度（PROGRESS.md）](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)
