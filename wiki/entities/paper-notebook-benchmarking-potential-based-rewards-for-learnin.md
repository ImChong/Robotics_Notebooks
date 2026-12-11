---
type: entity
tags: [paper, humanoid-paper-notebooks, paper-notebook-planned]
status: complete
updated: 2026-12-10
arxiv: "2307.10142"
summary: "Benchmarking Potential Based Rewards for Learning Humanoid Locomotion：列入 Paper Notebooks PROGRESS.md 待深读清单；深读笔记完成后补成完整摘要。"
original: ../../sources/papers/humanoid_pnb_benchmarking-potential-based-rewards-for-learnin.md
sources:
  - ../../sources/papers/humanoid_pnb_benchmarking-potential-based-rewards-for-learnin.md
related:
  - ../overview/paper-notebook-category-05-locomotion.md
  - ../overview/humanoid-paper-notebooks-index.md
---

# Benchmarking Potential Based Rewards for Learning Humanoid Locomotion

**Benchmarking Potential Based Rewards for Learning Humanoid Locomotion** 已列入 [Robot Learning Paper Notebooks](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html) 的 **PROGRESS.md 待深读** 清单（分类：05_Locomotion）。本页 **还没有深读笔记**：只给出这篇论文的分类位置与原文入口，方法细节与数据请直接看原文。

## 一句话定义

Benchmarking Potential Based Rewards for Learning Humanoid Locomotion 的人形机器人学习论文条目，当前处于 Paper Notebooks 阅读进度（待深读）阶段。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制基础设施 |
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |

## 为什么重要

- 这篇已排进 Paper Notebooks 的待读清单，可以从 [机器人学习论文笔记总索引](../overview/humanoid-paper-notebooks-index.md) 与分类页找到同一批工作。
- 在笔记写出来之前，这里只保留分类位置与原文入口，不给方法结论；训练流程见下方「流程总览」。

## 流程总览

```mermaid
flowchart TD
    OBS["观测 s（38 维，含噪声）<br/>关节位置/速度、机身高度与速度<br/>重力方向、足接触、速度指令、clock phase"] --> POL["策略网络（单一 NN）"]
    POL --> ACT["关节位置目标 a（10 维，仅腿部）"]
    ACT --> PD["PD 力矩 τ = Kp(a − q) + Kd·q̇"]
    PD --> ENV["MIT Humanoid 仿真（IsaacGym）"]
    ENV --> OBS
    ENV --> RB["基线奖励<br/>速度跟踪、动作变化率、力矩、关节限位、终止"]
    ENV --> SH{"附加 shaping 形式"}
    SH -->|"DRS 直接奖励 R(s)"| RD["姿态 / 高度 / 关节正则项的瞬时值"]
    SH -->|"PBRS 令 Φ(s)=R(s)"| RP["γΦ(s′) − Φ(s)<br/>奖励状态改善量"]
    RB --> SUM["总奖励"]
    RD --> SUM
    RP --> SUM
    SUM --> PPO["PPO-Clip 训练策略"]
    PPO --> POL
    PPO --> CMP["比较收敛速度与对奖励缩放的鲁棒性"]
```

图依据：论文 §II-C、§III-A、§IV 开头（训练设置）/ Fig.2

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 分类 | 05_Locomotion |
| 深读状态 | 待撰写（[PROGRESS.md](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)） |
| 计划文件夹 | `papers/05_Locomotion/benchmarking-potential-based-rewards-for-learnin` |
| arXiv | <https://arxiv.org/abs/2307.10142> |

## 实验与评测

- 深读笔记尚未完成；量化 benchmark、消融与实机指标待笔记撰写后补充。

## 结论

**本页是该 benchmark 类工作的待读条目实体，只登记了它在阅读计划中的位置，尚不构成对其奖励设计结论的任何转述。**

- 现状：列入 Paper Notebooks 的 **PROGRESS.md 待深读** 清单，分类 05_Locomotion，深读笔记尚未撰写。
- 因此本页 **不含任何量化结论**：benchmark、消融与实机指标待笔记完成后补充——对一篇以对比实验为主体的工作，这一点尤其需要注意。
- 可用之处只有检索：经 [分类页](../overview/paper-notebook-category-05-locomotion.md) 与 [总索引](../overview/humanoid-paper-notebooks-index.md) 交叉定位，原文入口为 arXiv 2307.10142。

## 与其他工作对比

- 与 [paper-notebook-category-05-locomotion](../overview/paper-notebook-category-05-locomotion.md)、[humanoid-paper-notebooks-index](../overview/humanoid-paper-notebooks-index.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- [策略优化](../methods/policy-optimization.md) — 延伸阅读，了解策略学习的优化目标。
- [腿足运动控制](../tasks/locomotion.md) — 延伸阅读，对照腿足移动任务。

## 关联页面

- 分类页：[paper-notebook-category-05-locomotion](../overview/paper-notebook-category-05-locomotion.md)
- 总索引：[humanoid-paper-notebooks-index.md](../overview/humanoid-paper-notebooks-index.md)

## 参考来源

- [humanoid_pnb_benchmarking-potential-based-rewards-for-learnin.md](../../sources/papers/humanoid_pnb_benchmarking-potential-based-rewards-for-learnin.md)
- [Robot Learning Paper Notebooks · PROGRESS.md](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)
- 论文：<https://arxiv.org/abs/2307.10142>
- [arXiv PDF](https://arxiv.org/pdf/2307.10142)：已通读方法部分（实验与附录以略读为准）：摘要、§I、§II、§III（系统概览与奖励设计）、§IV 开头的训练设置

## 推荐继续阅读

- [Paper Notebooks 阅读进度（PROGRESS.md）](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)
