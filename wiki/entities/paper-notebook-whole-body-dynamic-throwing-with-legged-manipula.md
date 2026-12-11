---
type: entity
tags: [paper, humanoid-paper-notebooks, paper-notebook-planned]
status: complete
updated: 2026-12-10
arxiv: "2410.05681"
venue: "2024.10"
summary: "Whole-Body Dynamic Throwing with Legged Manipulators：列入 Paper Notebooks progress 待深读清单；深读笔记完成后补成完整摘要。"
original: ../../sources/papers/humanoid_pnb_whole-body-dynamic-throwing-with-legged-manipula.md
sources:
  - ../../sources/papers/humanoid_pnb_whole-body-dynamic-throwing-with-legged-manipula.md
related:
  - ../overview/paper-notebook-category-04-loco-manipulation-and-wbc.md
  - ../overview/humanoid-paper-notebooks-index.md
---

# Whole-Body Dynamic Throwing with Legged Manipulators

**Whole-Body Dynamic Throwing with Legged Manipulators** 已列入 [Robot Learning Paper Notebooks](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html) 的 **progress 待深读** 清单（分类：04_Loco-Manipulation_and_WBC）。本页 **还没有深读笔记**：只给出这篇论文的分类位置与原文入口，方法流程见 [流程总览](#流程总览)，数据与指标请直接看原文。

## 一句话定义

Whole-Body Dynamic Throwing with Legged Manipulators 的人形机器人学习论文条目，当前处于 Paper Notebooks 阅读进度（待深读）阶段。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制基础设施 |
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |

## 为什么重要

- 这篇已排进 Paper Notebooks 的待读清单，可以从 [机器人学习论文笔记总索引](../overview/humanoid-paper-notebooks-index.md) 与分类页找到同一批工作。
- 在笔记写出来之前，这里只保留分类位置、原文入口与依据论文方法部分绘制的 [流程总览](#流程总览)，不给性能结论。

## 流程总览

```mermaid
flowchart LR
    T["投掷目标（极坐标 θ̃、φ、r）"] --> PI
    S["状态：IMU 线速度、电机状态、上一动作、ball released、估计投掷位移（特权，课程中逐步替换为噪声）"] --> PI["循环 actor-critic 策略（Isaac Lab 并行 PPO）"]
    PI --> AJ["全身关节位置动作（DC 电机模型）"]
    PI --> AR["释放动作（超过 1 即释放球）"]
    AJ --> SIM["仿真：球初始在手中"]
    AR --> SIM
    SIM --> RT["r_throwing：抛体运动方程预测落点误差"]
    SIM --> RS["r_stability：无碰撞、基座高度、已投出（终步稀疏奖励）"]
    SIM --> RR["r_roll：人形侧倾惩罚"]
    RT --> RW["r = λ1·r_throwing + λ2·r_stability + λ3·r_roll"]
    RS --> RW
    RR --> RW
    RW -->|"PPO 更新"| PI
    SIM --> CUR["自适应课程：精度与稳定性达阈值则目标距离范围推进 1%"]
    CUR --> T
    PI -.-> HW["迁移到人形机器人 Chuck 做硬件验证"]
```

图依据：论文 §III（A 任务定义、B 奖励/状态/动作、C 课程设计）。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 分类 | 04_Loco-Manipulation_and_WBC |
| 深读状态 | 待撰写（[progress.json](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/progress.json)） |
| 计划文件夹 | `papers/04_Loco-Manipulation_and_WBC/Whole-Body_Dynamic_Throwing_with_Legged_Manipulators` |

## 实验与评测

- 深读笔记尚未完成；量化 benchmark、消融与实机指标待笔记撰写后补充。

## 结论

**本页是待读条目，登记的是这篇 04_Loco-Manipulation_and_WBC 论文的阅读进度，而非对其方法的评价。**

- 页面可确证的信息只有分类归属与「待深读」状态；标题层面指向足式机械臂平台上的全身动态投掷。
- 「实验与评测」明确留空，投掷精度、距离等任何指标都需回到原文。
- 深读笔记完成后本页应补成完整摘要并链向笔记站。

## 与其他工作对比

- 与 [paper-notebook-category-04-loco-manipulation-and-wbc](../overview/paper-notebook-category-04-loco-manipulation-and-wbc.md)、[humanoid-paper-notebooks-index](../overview/humanoid-paper-notebooks-index.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- [策略优化](../methods/policy-optimization.md) — 延伸阅读，了解策略学习的优化目标。
- [PPO](../methods/ppo.md) — 延伸阅读，了解策略更新的目标与约束。

## 关联页面

- 分类页：[paper-notebook-category-04-loco-manipulation-and-wbc](../overview/paper-notebook-category-04-loco-manipulation-and-wbc.md)
- 总索引：[humanoid-paper-notebooks-index.md](../overview/humanoid-paper-notebooks-index.md)

## 参考来源

- [humanoid_pnb_whole-body-dynamic-throwing-with-legged-manipula.md](../../sources/papers/humanoid_pnb_whole-body-dynamic-throwing-with-legged-manipula.md)
- [Robot Learning Paper Notebooks · progress.json](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/progress.json)
- [arXiv PDF](https://arxiv.org/pdf/2410.05681)：已通读方法部分（实验与附录以略读为准）：§III 方法（任务定义、奖励、状态与动作、网络配置、课程设计）与 §IV 实验设置、仿真结果的主要部分

## 推荐继续阅读

- [Paper Notebooks 阅读进度（PROGRESS.md）](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)
