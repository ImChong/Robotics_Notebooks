---
type: entity
tags: [paper, humanoid-paper-notebooks, paper-notebook-planned]
status: complete
updated: 2026-12-10
arxiv: "2212.00541"
summary: "Predictive Sampling：列入 Paper Notebooks PROGRESS.md 待深读清单；深读笔记完成后补成完整摘要。"
original: ../../sources/papers/humanoid_pnb_predictive-sampling-real-time-behaviour-synthesi.md
sources:
  - ../../sources/papers/humanoid_pnb_predictive-sampling-real-time-behaviour-synthesi.md
related:
  - ../overview/paper-notebook-category-14-human-motion.md
  - ../overview/humanoid-paper-notebooks-index.md
---

# Predictive Sampling

**Predictive Sampling: Real-time Behaviour Synthesis with MuJoCo** 已列入 [Robot Learning Paper Notebooks](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html) 的 **PROGRESS.md 待深读** 清单（分类：14_Human_Motion）。本页 **还没有深读笔记**：只给出这篇论文的分类位置与原文入口，方法细节与数据请直接看原文。

## 一句话定义

Predictive Sampling 的人形机器人学习论文条目，当前处于 Paper Notebooks 阅读进度（待深读）阶段。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制基础设施 |
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |

## 为什么重要

- 这篇已排进 Paper Notebooks 的待读清单，可以从 [机器人学习论文笔记总索引](../overview/humanoid-paper-notebooks-index.md) 与分类页找到同一批工作。
- 在笔记写出来之前，这里只保留分类位置与原文入口，并在「流程总览」给出据论文方法部分整理的预测控制与 Predictive Sampling 流程，不给实验结论。

## 流程总览

```mermaid
flowchart LR
    subgraph AG["Agent（重复）"]
        A1["从名义计划 Π 读取当前动作 u"]
        A2["施加到被控系统"]
        A1 --> A2
    end
    subgraph PL["Planner（异步重复）"]
        P1["测量当前状态 x"]
        P2["以名义计划 Π(θ) 热启动<br/>优化有限时域目标 J"]
        P3["更新 Π"]
        P1 --> P2 --> P3
    end
    subgraph PS["Predictive Sampling 一次迭代（Algorithm 4）"]
        S1["采样 N-1 组样条参数 θ_i ~ N(θ, σ²)<br/>并将动作限幅到控制范围"]
        S2["连同名义 θ 共 N 组<br/>从 x 并行 rollout"]
        S3["取总回报最优者<br/>θ ← argmin J(θ_i)"]
        S1 --> S2 --> S3
    end
    P3 -.->|"Predictive Sampling 作为其中一种 planner"| PS
    P3 -->|"更新后的名义计划"| A1
```

图依据：论文 §2 Algorithm 1（异步预测控制）、§3.4 Planners 中的 Predictive Sampling 与 Algorithm 4。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 分类 | 14_Human_Motion |
| 深读状态 | 待撰写（[PROGRESS.md](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)） |
| 计划文件夹 | `papers/14_Human_Motion/predictive-sampling-real-time-behaviour-synthesi` |
| arXiv | <https://arxiv.org/abs/2212.00541> |

## 实验与评测

- 深读笔记尚未完成；量化 benchmark、消融与实机指标待笔记撰写后补充。

## 结论

**本页目前是待读条目而非内容实体：Predictive Sampling 已进入 Paper Notebooks 待深读清单，机制层面仅有「流程总览」一图，尚无深读归纳。**

- 现阶段可确认的只有策展元数据：分类 14_Human_Motion、arXiv 2212.00541、深读笔记待撰写。
- 页面的作用只是登记，让你能从分类页与总索引找到这篇论文。
- 机制、实验与适用边界须等深读笔记完成后回填；在此之前不宜把本页当作可引用的技术结论来源。

## 与其他工作对比

- 与 [paper-notebook-category-14-human-motion](../overview/paper-notebook-category-14-human-motion.md)、[humanoid-paper-notebooks-index](../overview/humanoid-paper-notebooks-index.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- 分类页：[paper-notebook-category-14-human-motion](../overview/paper-notebook-category-14-human-motion.md)
- 总索引：[humanoid-paper-notebooks-index.md](../overview/humanoid-paper-notebooks-index.md)
- [Model Predictive Control (MPC，模型预测控制)](../methods/model-predictive-control.md)：Predictive Sampling 作为 MuJoCo MPC 中的异步预测规划器，通过热启动名义样条计划与有限时域滚动优化实现实时行为合成。
- [Model Predictive Path Integral (MPPI)](../methods/mppi.md)：Predictive Sampling 依靠零阶高斯采样与并行仿真 rollout 评估替代梯度求解，与 MPPI 同属基于采样的实时预测控制范式。

## 参考来源

- [humanoid_pnb_predictive-sampling-real-time-behaviour-synthesi.md](../../sources/papers/humanoid_pnb_predictive-sampling-real-time-behaviour-synthesi.md)
- [Robot Learning Paper Notebooks · PROGRESS.md](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)
- 论文：<https://arxiv.org/abs/2212.00541>
- [arXiv PDF](https://arxiv.org/pdf/2212.00541)：已通读方法部分（实验与附录以略读为准）：§1 引言、§2 Background、§3 MuJoCo MPC（含 Predictive Sampling 算法）

## 推荐继续阅读

- [Paper Notebooks 阅读进度（PROGRESS.md）](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)
