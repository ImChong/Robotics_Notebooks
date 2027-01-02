---
type: entity
tags: [paper, curated-index, awesome-real2sim2real, sun254667-r2s2r]
status: complete
updated: 2027-01-02
arxiv: "2503.01255"
venue: "arXiv 2025"
summary: "Investigates the underexplored impact of Static friction on the Sim2Real gap, proposing a Static friction-aware domain randomization method to bridge the simulation-to-reality transfer"
related:
  - ../entities/awesome-real2sim2real.md
  - ../overview/sun-awesome-r2s2r-technology-map.md
  - ../methods/reinforcement-learning.md
  - ../methods/crisp-real2sim.md
  - ../tasks/locomotion.md
  - ../tasks/manipulation.md
  - ../overview/freedof-sim2real-44-papers-technology-map.md
sources:
  - ../../sources/papers/freedof_sim2real_44_catalog.md
  - ../../sources/papers/sun_awesome_r2s2r_2503_01255_impact-of-static-friction-on-sim2real-in.md
  - ../../sources/papers/sun_awesome_r2s2r_catalog.md
  - ../../sources/repos/awesome-real2sim2real.md
  - ../../sources/blogs/wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23.md
original: ../../sources/papers/sun_awesome_r2s2r_2503_01255_impact-of-static-friction-on-sim2real-in.md
authors:
  - "Xiaoyi Hu"
  - "Qiao Sun"
  - "Bailin He"
  - "Haojie Liu"
  - "Xueyi Zhang"
  - "Chunpeng lu"
  - "Jiangwei Zhong"
---

# Impact of Static Friction on Sim2Real in Robotic Reinforcement Learning

**Impact of Static Friction on Sim2Real in Robotic Reinforcement Learning** 收录于 [Awesome-Real2Sim2Real](https://github.com/sun254667/Awesome-Real2Sim2Real) **第 016/063** 篇，分组 **23 Domain Randomization & Adaptation**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2503.01255v1 作者元数据](https://arxiv.org/abs/2503.01255v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

Investigates the underexplored impact of Static friction on the Sim2Real gap, proposing a Static friction-aware domain randomization method to bridge the simulation-to-reality transfer

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 仿真策略迁移到真机 |
| Real2Sim | Real to Simulation | 真机数据重建/校准仿真 |
| R2S2R | Real2Sim2Real | 真机→仿真→真机闭环 |
| DR | Domain Randomization | 域随机化 |

## 为什么重要

- Investigates the underexplored impact of Static friction on the Sim2Real gap, proposing a Static friction-aware domain randomization method to bridge the simulation-to-reality transfer
- 想横向对照同一分组的其他工作，可以从 [Awesome-Real2Sim2Real 技术地图](../overview/sun-awesome-r2s2r-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome-Real2Sim2Real](../entities/awesome-real2sim2real.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    T["Teacher 阶段（RMA）：特权观测 + 高程图，RL 训练"] --> S["Student 阶段：History Encoder 由本体感觉历史估计地形特征，行为克隆 Teacher 动作"]
    S --> D0["常规域随机化（不含静摩擦）训练并上真机"]
    D0 --> F["真机现象：只能倒走，向前走会摔倒"]
    F --> A1["方案一 Actuator Net：用倒走数据训练 f_motor，输入关节位置与速度历史，输出力矩"]
    A1 --> A2["仿真中以 f_motor 替换 PD 控制器，重新做 Teacher-Student 训练"]
    A2 --> A3["结果：平地稳定行走，楼梯失败"]
    F --> B1["方案二：单关节动力学建模，最小二乘辨识惯量、粘性摩擦、静摩擦"]
    B1 --> B2["把静摩擦加入域随机化"]
    B2 --> B3["迭代法：逐步微调引入静摩擦，真机严重抖动"]
    B2 --> B4["欺骗法 deception：大幅扩大静摩擦随机范围"]
    B4 --> B5["真机部署成功"]
```

图依据：论文 §III（RMA Teacher-Student）、§IV-A（Fig. 5 Actuator Net）、§V（静摩擦域随机化：迭代法与欺骗法）。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 016/063 |
| 分组 | 23 Domain Randomization & Adaptation |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2503.01255> |

## 核心机制（归纳）

### 策展导读要点

Investigates the underexplored impact of Static friction on the Sim2Real gap, proposing a Static friction-aware domain randomization method to bridge the simulation-to-reality transfer

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2503.01255) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-r2s2r-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-r2s2r-technology-map.md) 的 **23 Domain Randomization & Adaptation** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Impact of Static Friction on Sim2Real in Robotic Reinforcement Learning」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **23 Domain Randomization & Adaptation**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **静摩擦域差异建模与校准**：依据 `arXiv:2503.01255`，刚体接触仿真中的静摩擦与动态/黏滞摩擦耦合失配是造成 RL 策略真机起步失败的主因，工程标定建议按关节空载与带载分段辨识并配合对称摩擦 randomize（清单未挂载官方源码）。

## 源码运行时序图

> 不适用：本条目为基于 `arXiv:2503.01255` 的论文实体节点，清单元数据未绑定可运行官方源码仓库，无源码入口可供绘制运行时序图。

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome-Real2Sim2Real](../entities/awesome-real2sim2real.md)
- 技术地图：[Awesome-Real2Sim2Real 技术地图](../overview/sun-awesome-r2s2r-technology-map.md)
- 方法/任务：[reinforcement-learning.md](../methods/reinforcement-learning.md)、[locomotion.md](../tasks/locomotion.md)

## 参考来源

- [`sources/papers/sun_awesome_r2s2r_2503_01255_impact-of-static-friction-on-sim2real-in.md`](../../sources/papers/sun_awesome_r2s2r_2503_01255_impact-of-static-friction-on-sim2real-in.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_r2s2r_catalog.md`](../../sources/papers/sun_awesome_r2s2r_catalog.md) — 列表总表
- [`sources/repos/awesome-real2sim2real.md`](../../sources/repos/awesome-real2sim2real.md)
- 论文：<https://arxiv.org/abs/2503.01255>
- [arXiv PDF](https://arxiv.org/pdf/2503.01255)：已通读方法部分（实验与附录以略读为准）：§III–§V（含 Fig. 2/4/5 与 Table II）；§VI 实验结果仅略读

## 推荐继续阅读

- [Awesome-Real2Sim2Real 仓库](https://github.com/sun254667/Awesome-Real2Sim2Real)
- [原文](https://arxiv.org/abs/2503.01255)
