---
type: entity
tags: [paper, humanoid-paper-notebooks, paper-notebook-planned]
status: complete
updated: 2026-12-10
arxiv: "2508.08258"
summary: "Humanoid Robot Acrobatics Utilizing Complete Articulated Rigid Body Dynamics：列入 Paper Notebooks PROGRESS.md 待深读清单；深读笔记完成后补成完整摘要。"
original: ../../sources/papers/humanoid_pnb_humanoid-robot-acrobatics-utilizing-complete-art.md
sources:
  - ../../sources/papers/humanoid_pnb_humanoid-robot-acrobatics-utilizing-complete-art.md
related:
  - ../overview/paper-notebook-category-13-physics-based-animation.md
  - ../overview/humanoid-paper-notebooks-index.md
---

# Humanoid Robot Acrobatics Utilizing Complete Articulated Rigid Body Dynamics

**Humanoid Robot Acrobatics Utilizing Complete Articulated Rigid Body Dynamics** 已列入 [Robot Learning Paper Notebooks](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html) 的 **PROGRESS.md 待深读** 清单（分类：13_Physics-Based_Animation）。本页 **还没有深读笔记**：只给出这篇论文的分类位置与原文入口，方法细节与数据请直接看原文。

## 一句话定义

Humanoid Robot Acrobatics Utilizing Complete Articulated Rigid Body Dynamics 的人形机器人学习论文条目，当前处于 Paper Notebooks 阅读进度（待深读）阶段。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制基础设施 |
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |

## 为什么重要

- 这篇已排进 Paper Notebooks 的待读清单，可以从 [机器人学习论文笔记总索引](../overview/humanoid-paper-notebooks-index.md) 与分类页找到同一批工作。
- 在笔记写出来之前，这里只保留分类位置与原文入口；方法流程见下方「流程总览」，实验结论以论文为准。

## 流程总览

```mermaid
flowchart TD
    T["任务目标：起跳目标位置与落地姿态等"] --> BAL["弹道目标解：起跳速度、飞行时间、起跳时质心与角动量目标"]
    SSDP["SSDP 抽象：单刚体质心（总质量不变、转动惯量可调）+ 无质量支撑几何"] -.-> LTO
    SSDP -.-> FTO
    SSDP -.-> NTO
    BAL --> LTO["起跳阶段轨迹优化 QP：最小化接触力平方和，含动力学、摩擦、压力中心约束"]
    BAL --> FTO["飞行阶段轨迹优化：惯量整形，角动量守恒，使落地时躯干朝向达标"]
    T --> NTO["着陆阶段轨迹优化：与起跳程序类似"]
    LTO --> WBC
    FTO --> WBC
    NTO --> WBC
    WBC["按阶段切换的 OPWBC 全身控制器：任务、约束、姿态三层优先级"] --> TQ["关节力矩，MuJoCo 仿真"]
    subgraph TASKS["各阶段控制任务"]
        L["起跳 / 着陆：质心与角动量；约束：关节限位、外部碰撞、自碰撞"]
        F["飞行：惯量、驱动关节角动量贡献、落脚足；姿态：肢体姿态"]
    end
    WBC --- TASKS
```

图依据：论文 §III（规划与轨迹优化：SSDP 抽象、起跳 / 飞行 / 着陆）、§IV（控制器）/ Fig. 1–4。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 分类 | 13_Physics-Based_Animation |
| 深读状态 | 待撰写（[PROGRESS.md](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)） |
| 计划文件夹 | `papers/13_Physics-Based_Animation/humanoid-robot-acrobatics-utilizing-complete-art` |
| arXiv | <https://arxiv.org/abs/2508.08258> |

## 实验与评测

- 深读笔记尚未完成；量化 benchmark、消融与实机指标待笔记撰写后补充。

## 结论

**本页是这项「完整多体动力学做人形特技」工作的阅读进度待读，不是方法归纳：页面里可确定的只有分类归属与论文入口，动力学建模如何支撑特技动作待深读笔记补齐。**

- 页面正文未给出任何方法、指标或消融，「实验与评测」已明确标注待笔记完成后补充。
- 适用边界：可用于按 13_Physics-Based_Animation 分类检索与追踪阅读进度，不可当作该工作的结论来引用。
- 深读笔记完成后，本页会补上笔记链接与实质要点。

## 与其他工作对比

- 与 [paper-notebook-category-13-physics-based-animation](../overview/paper-notebook-category-13-physics-based-animation.md)、[humanoid-paper-notebooks-index](../overview/humanoid-paper-notebooks-index.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- 分类页：[paper-notebook-category-13-physics-based-animation](../overview/paper-notebook-category-13-physics-based-animation.md)
- 总索引：[humanoid-paper-notebooks-index.md](../overview/humanoid-paper-notebooks-index.md)

## 关联页面

- [人形运动控制](../tasks/humanoid-locomotion.md)：了解人形行走任务。
- [逆动力学控制](../methods/inverse-dynamics-control.md)：了解动力学与力矩计算。

## 参考来源

- [humanoid_pnb_humanoid-robot-acrobatics-utilizing-complete-art.md](../../sources/papers/humanoid_pnb_humanoid-robot-acrobatics-utilizing-complete-art.md)
- [Robot Learning Paper Notebooks · PROGRESS.md](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)
- 论文：<https://arxiv.org/abs/2508.08258>
- [arXiv PDF](https://arxiv.org/pdf/2508.08258)：已通读方法部分（实验与附录以略读为准）：摘要、§II 开头（刚体动力学与 OPWBC 回顾）、§III 规划与轨迹优化、§IV 控制器、§V 仿真设置

## 推荐继续阅读

- [机器人论文阅读笔记：Humanoid Robot Acrobatics Utilizing Complete Articulated Rigid Body Dynamics](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/13_Physics-Based_Animation/Humanoid_Robot_Acrobatics_Utilizing_Complete_Articulated_Rigid_Body_Dynamics/Humanoid_Robot_Acrobatics_Utilizing_Complete_Articulated_Rigid_Body_Dynamics.html)
- [Paper Notebooks 阅读进度（PROGRESS.md）](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)
