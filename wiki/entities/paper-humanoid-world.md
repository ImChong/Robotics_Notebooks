---
type: entity
project_id: humanoid-world
tags: [paper, humanoid, benchmark, loco-manipulation, sim2real, ntu]
status: complete
updated: 2026-12-11
arxiv: "2612.11498"
project: "https://humanoidworld.github.io/"
summary: "用 50 个实景重建和 100 个任务评估 G1 和 H2 的全身移动操作、灵巧操作以及仿真到实机迁移。"
original: ../../sources/papers/humanoid_world_arxiv_2612_11498.md
sources:
  - ../../sources/papers/humanoid_world_arxiv_2612_11498.md
related:
  - ./newton-physics.md
  - ../tasks/loco-manipulation.md
  - ../methods/sim2real-transfer-workflow.md
---

# Humanoid World：从仿真到真机的人形移动操作基准 | Humanoid World: A Comprehensive Benchmark for Humanoid Loco-Manipulation from Simulation to the Real World

## 一句话定义

Humanoid World 从真实空间重建仿真场景，配以可操作资产及阶段成功判据，用来评估机器人能否把行走、全身姿态与手部操作接起来。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| 3DGS | 3D Gaussian Splatting | 还原现场视角外观 |
| LiDAR | Light Detection and Ranging | 提供度量几何 |
| FI | Foundational Interaction | 基础交互任务 |
| DM | Dexterous Manipulation | 灵巧操作任务 |
| LH | Long-Horizon | 跨阶段或跨房间长程任务 |

## 为什么重要

[人形移动操作](../tasks/loco-manipulation.md)容易被场景中微小的接触、站位或通行误差拖垮；仿真要评估的不只是画面像不像，还要检验物体能否正确响应、任务在不同场景如何失败。

## 核心原理

用实拍图像和点云组合恢复 50 个家庭、办公、酒店等空间的几何与外观。约 1,000 个可交互资产运行在 [Newton 物理引擎](./newton-physics.md) 上，涵盖刚体、铰接体、可变形物、颗粒和液体。编码智能体建立碰撞几何、关节与材料参数，再做三步验证：按实测尺寸与关节行程做几何对齐，按实测质量及参考交互校准摩擦、阻尼等参数，最后通过任务执行检查资产响应。3DGS 负责呈现外观，不能替代碰撞与接触模型。任务库的 100 项是 40 项基础、20 项灵巧、40 项长程；论文详细定量结果仅覆盖其中子集。Humanoid Composer 把任务拆成阶段，对每阶段调用技能并检查条件，失败反馈用于回退和修改；通过的执行留下仿真示范。此数据生成环节使用仿真中的特权状态，不等于部署策略可以读取该状态。

## 流程总览

```mermaid
flowchart LR
    A["现场 LiDAR 与图像"] --> B["度量几何与 3DGS 外观"]
    C["生成碰撞几何、关节与材料参数"] --> V["几何对齐、动力学校准、任务执行验证"]
    V --> P["Newton 模拟交互与物体状态"]
    P --> D["可交互仿真场景"]
    B --> D
    D --> E["Composer 组合技能并检查阶段谓词"]
    E --> F["仿真示范与训练"]
    F --> G["同场景和跨场景评估"]
    F --> H["G1 真机零样本或少样本"]
```

## 工程实践

- 机构：南洋理工大学 MARS Lab、特伦托大学、Sharpa、新加坡具身人工智能中心。仿真使用配 Inspire 手的 G1 与配 Sharpa Wave 手的 H2，不把 H2 仿真任务看成 G1 实机证据。
- 固定任务阶段、相机与低层控制版本后比较策略。如果在做[仿真到真机](../methods/sim2real-transfer-workflow.md)，同时记录路线漂移、末端接触偏差和阶段通过率，不只记录整任务结果。
- [Newton 上游仓库](https://github.com/newton-physics/newton)采用 Apache-2.0；该许可不能推及 Humanoid World 的训练、评测代码或资产。

### 源码运行时序图

**不适用**：截至 2026-12-11，[项目主页](https://humanoidworld.github.io/)仍标注 `Code Soon`，未核实可运行的 Humanoid World 官方仓库或完整资产包。上图是论文流程，不是源码调用图；本文未用 Newton 复跑基准。

## 评测与结果

标准仿真表 3 每个策略与任务组合 50 次；例如脚踏垃圾桶的 GR00T N1.7 为 66%、Ψ0 为 64%、ACT 为 16%。对应 G1 真机表 13 如下：

| 任务与训练设置 | GR00T N1.7 | Ψ0 | ACT |
|---|---:|---:|---:|
| 篮筐运输，仅仿真训练 | 60% | 54% | 50% |
| 椅子摆位，仅仿真训练 | 30% | 16% | 0% |
| 柜门关闭，仅仿真训练 | 78% | 70% | 50% |
| 脚踏垃圾桶，仅仿真训练 | 0% | 0% | 0% |
| 脚踏垃圾桶，仅 10 条真机示范 | 0% | 0% | 0% |
| 脚踏垃圾桶，仿真预训练 + 10 条真机示范 | 40% | 20% | 0% |

三个基础任务的九个策略–任务对在仿真与实机的 Pearson 相关系数为 0.910，但实机平均低 23.1 个百分点。这个小范围相关性不可推成全基准的仿真可靠性。

**跨房间取瓶（§5.4，图 6，仿真 G1）：** GR00T N1.7 与 Ψ₀ 最终均为 **2/50**，但平均阶段进度分别为 31% 与 24%。成功率相同不代表卡在同一步；论文记录的早期瓶颈主要在开门与取瓶。

## 对比与选型

同一脚踏垃圾桶任务的标准仿真成绩不能代表真机：仅仿真训练的三种策略在 G1 上均为 0%；加 10 条示范后也只有部分策略改善。迁移结论应按任务及训练设置报告。

## 结论

对这组 G1 实验，实景仿真能帮助筛选基础任务策略，但不能取代长程任务实机验收。

- 协议先分清基础任务、灵巧任务和多阶段任务。
- 基础零样本的实机成绩跨任务差异明显，优先看同检查点成对比较。
- 脚踏垃圾桶的对角走位偏差会累积，抓取与踩踏对站位敏感；排查时按阶段定位首个失败。
- 仿真预训练加少量真机数据的收益依赖策略；不能说十条真机数据固定足够。

## 局限与风险

论文真机评测只在 G1 与指定任务上，不支持把所有场景、100 项任务或 H2 都视作实机验过。场景静态重建质量、资产参数拟合与低层控制器跟踪误差属于不同迁移问题。

## 关联页面

- [AWKN-Mark](./paper-awkn-mark.md) — 43-DoF T800阶段子指令及物理评分；两策略四任务真仿对照。

- [Newton 物理引擎](./newton-physics.md)
- [人形移动操作](../tasks/loco-manipulation.md)
- [仿真到真机迁移流程](../methods/sim2real-transfer-workflow.md)
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)

## 参考来源

- [Humanoid World 原文与发布核查](../../sources/papers/humanoid_world_arxiv_2612_11498.md)

## 推荐继续阅读

- [Humanoid World 作者榜单](https://humanoidworld.github.io/leaderboard.html)
