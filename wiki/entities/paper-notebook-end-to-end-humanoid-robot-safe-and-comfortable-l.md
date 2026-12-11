---
type: entity
tags: [paper, humanoid-paper-notebooks, paper-notebook-planned]
status: complete
updated: 2026-12-10
arxiv: "2508.07611"
summary: "End-to-End Humanoid Robot Safe and Comfortable Locomotion Policy：列入 Paper Notebooks PROGRESS.md 待深读清单；深读笔记完成后补成完整摘要。"
original: ../../sources/papers/humanoid_pnb_end-to-end-humanoid-robot-safe-and-comfortable-l.md
sources:
  - ../../sources/papers/humanoid_pnb_end-to-end-humanoid-robot-safe-and-comfortable-l.md
related:
  - ../overview/paper-notebook-category-05-locomotion.md
  - ../overview/humanoid-paper-notebooks-index.md
---

# End-to-End Humanoid Robot Safe and Comfortable Locomotion Policy

**End-to-End Humanoid Robot Safe and Comfortable Locomotion Policy** 已列入 [Robot Learning Paper Notebooks](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html) 的 **PROGRESS.md 待深读** 清单（分类：05_Locomotion）。本页 **还没有深读笔记**：只给出这篇论文的分类位置与原文入口，方法细节与数据请直接看原文。

## 一句话定义

End-to-End Humanoid Robot Safe and Comfortable Locomotion Policy 的人形机器人学习论文条目，当前处于 Paper Notebooks 阅读进度（待深读）阶段。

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
    PC["LiDAR 点云历史（Livox Mid-360）"] --> FPS["最远点采样与特征提取，得到 64 维 LiDAR 特征"]
    FPS --> GRU["GRU 处理 LiDAR 特征历史"]
    PROP["本体感觉与指令历史（10 步）"] --> CAT["拼接"]
    GRU --> CAT
    CAT --> MLP["MLP"]
    MLP --> ACT["actor 输出关节动作"]
    ACT --> SIMU["Isaac Sim 训练环境"]
    SIMU --> RWD["奖励：速度与偏航跟踪 + 舒适性奖励（近距离、接近速度 / 加速度、切向避障等）"]
    SIMU --> CST["代价：LDCBF 屏障代价、安全距离违反（0.8 m）、关节与力矩限位、自碰撞"]
    SIMU --> PRIV["特权信息：8 方向最近障碍距离与速度、全身接触力等"]
    PRIV --> CRI["奖励 critic 与安全 critic（额外输入特权信息）"]
    RWD --> P3O["P3O 约束强化学习"]
    CST --> P3O
    CRI --> P3O
    P3O -->|"更新"| ACT
```

图依据：论文 §IV-A（网络输入与架构）、§IV-B（LDCBF 代价）、§IV-C / §IV-D（奖励、代价与 P3O）/ Fig. 2、Table I。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 分类 | 05_Locomotion |
| 深读状态 | 待撰写（[PROGRESS.md](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)） |
| 计划文件夹 | `papers/05_Locomotion/end-to-end-humanoid-robot-safe-and-comfortable-l` |
| arXiv | <https://arxiv.org/abs/2508.07611> |

## 实验与评测

- 深读笔记尚未完成；量化 benchmark、消融与实机指标待笔记撰写后补充。

## 结论

**本页目前只能支撑一个结论：这是一条已进入 05_Locomotion 深读队列、但尚未产出笔记的条目，它现在的价值只是可检索，而不是内容。**

- 页面能确证的信息仅限分类（05_Locomotion）、arXiv 编号与计划文件夹路径；「安全」与「舒适」如何被定义、如何被优化，本页均无依据。
- 因此本页 **不可作为技术判断依据**：机制与指标应回到论文原文，或等 PROGRESS.md 追踪的深读笔记完成后再引用。
- 定位是 **待读条目**，方便你按分类找到它；笔记完成后应补成完整摘要，并重写本节为面向内容的结论。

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

- [humanoid_pnb_end-to-end-humanoid-robot-safe-and-comfortable-l.md](../../sources/papers/humanoid_pnb_end-to-end-humanoid-robot-safe-and-comfortable-l.md)
- [Robot Learning Paper Notebooks · PROGRESS.md](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)
- 论文：<https://arxiv.org/abs/2508.07611>
- [arXiv PDF](https://arxiv.org/pdf/2508.07611)：已通读方法部分（实验与附录以略读为准）：摘要、§III 定义、§IV 方法（网络输入与架构、LDCBF 代价、奖励与代价、P3O 训练）、§V-A 实验设置

## 推荐继续阅读

- [Paper Notebooks 阅读进度（PROGRESS.md）](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)
