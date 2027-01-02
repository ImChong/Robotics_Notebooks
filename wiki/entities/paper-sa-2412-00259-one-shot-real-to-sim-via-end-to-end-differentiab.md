---
type: entity
tags: [paper, curated-index, awesome-real2sim2real, sun254667-r2s2r]
status: complete
updated: 2027-01-02
arxiv: "2412.00259"
venue: "IEEE Robotics and Automation Letters 2025"
summary: "One-shot real-to-sim via end-to-end differentiable simulation and rendering"
related:
  - ../entities/awesome-real2sim2real.md
  - ../overview/sun-awesome-r2s2r-technology-map.md
  - ../methods/reinforcement-learning.md
  - ../methods/crisp-real2sim.md
  - ../tasks/locomotion.md
  - ../tasks/manipulation.md
  - ../entities/paper-realsimloop.md
sources:
  - ../../sources/papers/sun_awesome_r2s2r_2412_00259_one-shot-real-to-sim-via-end-to-end-diff.md
  - ../../sources/papers/sun_awesome_r2s2r_catalog.md
  - ../../sources/repos/awesome-real2sim2real.md
original: ../../sources/papers/sun_awesome_r2s2r_2412_00259_one-shot-real-to-sim-via-end-to-end-diff.md
authors:
  - "Yifan Zhu"
  - "Tianyi Xiang"
  - "Aaron Dollar"
  - "Zherong Pan"
institutions: [yale]
---

# One-Shot Real-to-Sim via End-to-End Differentiable Simulation and Rendering

**One-Shot Real-to-Sim via End-to-End Differentiable Simulation and Rendering** 收录于 [Awesome-Real2Sim2Real](https://github.com/sun254667/Awesome-Real2Sim2Real) **第 026/063** 篇，分组 **31 Real2Sim from Video**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2412.00259v4 作者元数据](https://arxiv.org/abs/2412.00259v4)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2412.00259v4) 中明确匹配的已注册机构：Yale University。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

One-shot real-to-sim via end-to-end differentiable simulation and rendering

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 仿真策略迁移到真机 |
| Real2Sim | Real to Simulation | 真机数据重建/校准仿真 |
| R2S2R | Real2Sim2Real | 真机→仿真→真机闭环 |
| DR | Domain Randomization | 域随机化 |

## 为什么重要

- One-shot real-to-sim via end-to-end differentiable simulation and rendering
- 想横向对照同一分组的其他工作，可以从 [Awesome-Real2Sim2Real 技术地图](../overview/sun-awesome-r2s2r-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome-Real2Sim2Real](../entities/awesome-real2sim2real.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    OBS["稀疏观测：RGB-D 图像、相机位姿<br/>末端位姿与接触力、分割掩码"] --> GP["几何先验：TripoSR 由单张分割 RGB 生成网格<br/>RANSAC + 带尺度 ICP 配准到首帧局部点云"]
    GP --> REP
    subgraph REP["可微物体表示 θ"]
        P["带法向有向点云 P"] -->|"可微 Poisson 求解（FFT）"| CHI["指示场网格 χ（128³）"]
        CHI -->|"可微 marching cubes"| MESH["三角网格 M"]
        PSI["外观颜色网格 ψ"] -->|"三线性插值到顶点"| MESH
        PH["物理参数：质量惯量、摩擦系数 μ"]
    end
    TER["地形：有向彩色点云 Pt<br/>被遮挡部分假设为平面补全，仅优化颜色"] --> SIM
    MESH --> SIM["可微刚体仿真器（LCP + 灵敏度分析）+ PyTorch3D 可微渲染"]
    PH --> SIM
    CTRL["机器人推动轨迹与控制 ⟨e_t, u_t⟩"] --> SIM
    SIM --> RIMG["渲染 RGB-D 与末端位置"]
    RIMG --> L["与观测比较的损失"]
    OBS --> L
    L -->|"梯度回传 θ"| REP
    subgraph OPT["两阶段优化"]
        ST1["阶段 1：仅首帧<br/>RGB / 深度 / 单向 Chamfer / 无穿透 / 静平衡 / 正则 / 平滑"]
        ST2["阶段 2：全时间步<br/>首帧损失 + 点云损失 + 机器人末端位置损失<br/>仅渲染两个中间帧和末帧"]
        ST1 --> ST2
    end
    L -.-> OPT
```

图依据：论文 §III–§IV / Fig.2

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 026/063 |
| 分组 | 31 Real2Sim from Video |
| 出处 | IEEE Robotics and Automation Letters 2025 |
| 论文 | <https://arxiv.org/abs/2412.00259> |

## 核心机制（归纳）

### 策展导读要点

One-shot real-to-sim via end-to-end differentiable simulation and rendering

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2412.00259) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-r2s2r-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-r2s2r-technology-map.md) 的 **31 Real2Sim from Video** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「One-Shot Real-to-Sim via End-to-End Differentiable Simulation and Rendering」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **31 Real2Sim from Video**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **可微物理与可微渲染单次辨识**：依据 `arXiv:2412.00259`，该工作联合有向点云、物体外观网格与物理参数 $\theta$ 通过端到端梯度回传反演接触力学参数，优化易受几何遮挡局部极小影响，实作建议结合平滑接触模型（清单未挂载官方源码）。

## 源码运行时序图

> 不适用：本条目为基于 `arXiv:2412.00259` 的论文实体节点，清单元数据未绑定可运行官方源码仓库，无源码入口可供绘制运行时序图。

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- [RealSimLoop](paper-realsimloop.md) — 在线视觉反馈与时变材料参数校准，和本页的一次性 Real-to-Sim 路线互补。
- 列表实体：[Awesome-Real2Sim2Real](../entities/awesome-real2sim2real.md)
- 技术地图：[Awesome-Real2Sim2Real 技术地图](../overview/sun-awesome-r2s2r-technology-map.md)
- 方法/任务：[reinforcement-learning.md](../methods/reinforcement-learning.md)、[locomotion.md](../tasks/locomotion.md)

## 参考来源

- [`sources/papers/sun_awesome_r2s2r_2412_00259_one-shot-real-to-sim-via-end-to-end-diff.md`](../../sources/papers/sun_awesome_r2s2r_2412_00259_one-shot-real-to-sim-via-end-to-end-diff.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_r2s2r_catalog.md`](../../sources/papers/sun_awesome_r2s2r_catalog.md) — 列表总表
- [`sources/repos/awesome-real2sim2real.md`](../../sources/repos/awesome-real2sim2real.md)
- 论文：<https://arxiv.org/abs/2412.00259>
- [arXiv PDF](https://arxiv.org/pdf/2412.00259)：已通读方法部分（实验与附录以略读为准）：§I–§IV（III 问题定义、IV-A 至 IV-C）；§V 实验未读

## 推荐继续阅读

- [Awesome-Real2Sim2Real 仓库](https://github.com/sun254667/Awesome-Real2Sim2Real)
- [原文](https://arxiv.org/abs/2412.00259)
