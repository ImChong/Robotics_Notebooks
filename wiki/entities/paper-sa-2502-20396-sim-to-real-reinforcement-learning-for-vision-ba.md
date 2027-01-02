---
type: entity
tags: [paper, curated-index, awesome-real2sim2real, sun254667-r2s2r, humanoid-paper-notebooks]
status: complete
updated: 2027-01-02
arxiv: "2502.20396"
venue: "arXiv 2025"
summary: "Introduces a practical sim-to-real RL recipe that trains a humanoid robot to perform three challenging dexterous manipulation tasks: grasp-and-reach, box lift and bimanual handover"
related:
  - ../entities/awesome-real2sim2real.md
  - ../overview/sun-awesome-r2s2r-technology-map.md
  - ../methods/reinforcement-learning.md
  - ../methods/crisp-real2sim.md
  - ../tasks/locomotion.md
  - ../tasks/manipulation.md
  - ../overview/paper-notebook-category-06-manipulation.md
  - ../overview/humanoid-paper-notebooks-index.md
sources:
  - ../../sources/papers/sun_awesome_r2s2r_2502_20396_sim-to-real-reinforcement-learning-for-v.md
  - ../../sources/papers/sun_awesome_r2s2r_catalog.md
  - ../../sources/repos/awesome-real2sim2real.md
  - ../../sources/papers/humanoid_pnb_sim-to-real-reinforcement-learning-for-vision-ba.md
original: ../../sources/papers/sun_awesome_r2s2r_2502_20396_sim-to-real-reinforcement-learning-for-v.md
authors:
  - "Toru Lin"
  - "Kartik Sachdev"
  - "Linxi Fan"
  - "Jitendra Malik"
  - "Yuke Zhu"
---

# Sim-to-Real Reinforcement Learning for Vision-Based Dexterous Manipulation on...

**Sim-to-Real Reinforcement Learning for Vision-Based Dexterous Manipulation on Humanoids** 收录于 [Awesome-Real2Sim2Real](https://github.com/sun254667/Awesome-Real2Sim2Real) **第 004/063** 篇，分组 **21 Reinforcement Learning-based Sim2Real**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2502.20396v2 作者元数据](https://arxiv.org/abs/2502.20396v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

Introduces a practical sim-to-real RL recipe that trains a humanoid robot to perform three challenging dexterous manipulation tasks: grasp-and-reach, box lift and bimanual handover

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 仿真策略迁移到真机 |
| Real2Sim | Real to Simulation | 真机数据重建/校准仿真 |
| R2S2R | Real2Sim2Real | 真机→仿真→真机闭环 |
| DR | Domain Randomization | 域随机化 |

## 为什么重要

- Introduces a practical sim-to-real RL recipe that trains a humanoid robot to perform three challenging dexterous manipulation tasks: grasp-and-reach, box lift and bimanual handover
- 想横向对照同一分组的其他工作，可以从 [Awesome-Real2Sim2Real 技术地图](../overview/sun-awesome-r2s2r-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome-Real2Sim2Real](../entities/awesome-real2sim2real.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    subgraph A["A 实到仿建模"]
        AT["Autotune：采样 K 组参数建并行仿真环境，执行同一组关节目标"] --> SEL["与真机跟踪误差比较，选 MSE 最小的参数（物理参数 + URDF 常数）"]
        OBJ["物体用简单几何体 + 随机化物理参数近似"]
    end
    subgraph B["B 通用奖励设计"]
        RW["任务拆为接触目标（contact markers 与指尖距离）+ 物体目标（物体状态偏差）"]
    end
    subgraph C["C 样本高效策略学习"]
        INI["任务感知手位初始化：仿真中人类遥操作 casual 采集手物状态"] --> SUB["分任务专家策略 RL 训练"]
        SUB --> FIL["过滤高质量 rollout"]
        FIL --> GEN["蒸馏为通用策略"]
    end
    subgraph D["D 视觉 Sim2Real"]
        SAM["SAM2 分割并跟踪物体"] --> SP["第三视角：物体 3D 质心（稀疏）"]
        SAM --> DP["第一视角：物体深度图（稠密）"]
        DR["感知与动力学域随机化"]
    end
    A --> C
    B --> C
    C --> POL["视觉策略"]
    SP --> POL
    DP --> POL
    DR --> POL
    POL --> REAL["真机人形：双臂 + 多指手（Fourier GR1）"]
```

图依据：论文 §3（Our Recipe）与 Fig. 2；§4.1 感知设置。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 004/063 |
| 分组 | 21 Reinforcement Learning-based Sim2Real |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2502.20396> |

## 核心机制（归纳）

### 策展导读要点

Introduces a practical sim-to-real RL recipe that trains a humanoid robot to perform three challenging dexterous manipulation tasks: grasp-and-reach, box lift and bimanual handover

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2502.20396) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-r2s2r-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-r2s2r-technology-map.md) 的 **21 Reinforcement Learning-based Sim2Real** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Sim-to-Real Reinforcement Learning for Vision-Based Dexterous Manipulation on...」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **21 Reinforcement Learning-based Sim2Real**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **人形视觉灵巧操作 Sim-to-Real 配方**：依据 `arXiv:2502.20396`，多相机延迟对齐、域随机化、视觉蒸馏与动作滤波共同决定真机泛化表现，部署前需严格复核指尖接触与视觉遮挡边界（清单未直接挂载独立 Git 源码）。

## 源码运行时序图

> 不适用：本条目为基于 `arXiv:2502.20396` 的论文实体节点，清单元数据未绑定可运行官方源码仓库，无源码入口可供绘制运行时序图。

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome-Real2Sim2Real](../entities/awesome-real2sim2real.md)
- 技术地图：[Awesome-Real2Sim2Real 技术地图](../overview/sun-awesome-r2s2r-technology-map.md)
- 方法/任务：[reinforcement-learning.md](../methods/reinforcement-learning.md)、[locomotion.md](../tasks/locomotion.md)

## 参考来源

- [`sources/papers/sun_awesome_r2s2r_2502_20396_sim-to-real-reinforcement-learning-for-v.md`](../../sources/papers/sun_awesome_r2s2r_2502_20396_sim-to-real-reinforcement-learning-for-v.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_r2s2r_catalog.md`](../../sources/papers/sun_awesome_r2s2r_catalog.md) — 列表总表
- [`sources/repos/awesome-real2sim2real.md`](../../sources/repos/awesome-real2sim2real.md)
- 论文：<https://arxiv.org/abs/2502.20396>
- [humanoid_pnb_sim-to-real-reinforcement-learning-for-vision-ba.md](../../sources/papers/humanoid_pnb_sim-to-real-reinforcement-learning-for-vision-ba.md)
- [Robot Learning Paper Notebooks · PROGRESS.md](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)
- [arXiv PDF](https://arxiv.org/pdf/2502.20396)：已通读方法部分（实验与附录以略读为准）：§3.1–§3.4（含 Algorithm 1 与 Fig. 2）、§4.1–§4.2；§4.3 之后实验以略读为准

## 推荐继续阅读

- [Awesome-Real2Sim2Real 仓库](https://github.com/sun254667/Awesome-Real2Sim2Real)
- [原文](https://arxiv.org/abs/2502.20396)
