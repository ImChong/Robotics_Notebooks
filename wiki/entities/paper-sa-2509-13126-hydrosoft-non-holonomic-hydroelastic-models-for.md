---
type: entity
tags: [paper, curated-index, awesome-touch, sun254667-touch]
status: complete
updated: 2026-10-06
arxiv: "2509.13126"
venue: "arXiv 2025"
summary: "Computationally efficient non-holonomic hydroelastic model for path-dependent contact force distributions and dynamic surface area variations."
related:
  - ../entities/awesome-touch.md
  - ../overview/sun-awesome-touch-technology-map.md
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - ../tasks/bimanual-manipulation.md
original:
  - ../../sources/papers/sun_awesome_touch_2509_13126_hydrosoft-non-holonomic-hydroelastic-mod.md
sources:
  - ../../sources/papers/sun_awesome_touch_2509_13126_hydrosoft-non-holonomic-hydroelastic-mod.md
  - ../../sources/papers/sun_awesome_touch_catalog.md
  - ../../sources/repos/awesome-touch.md
---

# Hydrosoft

**Hydrosoft: Non-Holonomic Hydroelastic Models for Compliant Tactile Manipulation** 收录于 [Awesome Touch](https://github.com/sun254667/awesome-touch) **第 048/065** 篇，分组 **Tactile Simulation & Sim2Real**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Computationally efficient non-holonomic hydroelastic model for path-dependent contact force distributions and dynamic surface area variations.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VTLA | Vision-Tactile-Language-Action | 视–触–语言–动作策略 |
| WM | World Model | 视触觉前向预测 |
| WAM | World Action Model | 世界–动作联合建模 |
| Sim2Real | Simulation to Real | 仿真到真机迁移 |

## 为什么重要

- Computationally efficient non-holonomic hydroelastic model for path-dependent contact force distributions and dynamic surface area variations.
- 想横向对照同一分组的其他工作，可以从 [Awesome Touch 技术地图](../overview/sun-awesome-touch-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome Touch](../entities/awesome-touch.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
  PRB["问题设定：已知几何与物理参数的刚体物体，机器人通过 N 个被动柔顺元件（触觉传感器）操作，输出附着点 SE(3) 位姿序列"] --> HYD["Hydroelastic 接触：由 SDF 穿透量和面积给出法向力，Coulomb 摩擦给出切向力"]
  HYD --> NH["非完整增量 hydroelastic 模型：跟踪穿透位移累计力，投影到摩擦锥，物体离开 H 时力复位"]
  NH --> SM["平滑版本：令 α_d = 1，并用 sigmoid 替代 Heaviside，使模型可微、利于梯度优化"]
  subgraph QD["准动力学单步 f_dyn(x_k, u_k)，状态 x = (物体位姿, 元件位姿, 接触力)"]
    S1["1. 施加控制：q^H_{k+1} = q^H_k + u_k"] --> S2["2. 汇总接触力得到作用在物体上的 wrench"]
    S2 --> S3["3. 积分物体动力学"]
    S3 --> S4["4. 计算下一时刻接触力"]
  end
  SM --> S2
  S4 --> MPC
  subgraph MPC["MPC 轨迹优化（Algorithm 1：迭代 cross-entropy + 梯度）"]
    M1["从控制分布采样 B 条控制序列"] --> M2["用 f_dyn 展开轨迹并计算代价 J，对控制做梯度下降"]
    M2 --> M3["取代价最低的 M 条精英轨迹更新分布参数"]
    M3 --> M4["执行最优轨迹的第一个控制 u_h，重新测量状态再求解（滚动时域）"]
  end
```

图依据：论文 §IV-A 至 §IV-E（含 Fig. 3 动力学计算图与 Algorithm 1）。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 048/065 |
| 分组 | Tactile Simulation & Sim2Real |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2509.13126> |

## 核心机制（归纳）

### 策展导读要点

Computationally efficient non-holonomic hydroelastic model for path-dependent contact force distributions and dynamic surface area variations.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2509.13126) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-touch-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-touch-technology-map.md) 的 **Tactile Simulation & Sim2Real** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Hydrosoft」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Tactile Simulation & Sim2Real**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **复现边界：** 本页作为策展清单索引节点，未独立公开可运行官方源码入口（见下方核查说明）；若官方后续发布可运行代码仓再补充入口分析。

### 源码运行时序图

**不适用**：已核对 arXiv:2509.13126 全文与清单记录，原文未提供可运行官方开源代码仓库与执行入口。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome Touch](../entities/awesome-touch.md)
- 技术地图：[Awesome Touch 技术地图](../overview/sun-awesome-touch-technology-map.md)
- 方法/任务：[vla.md](../methods/vla.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_touch_2509_13126_hydrosoft-non-holonomic-hydroelastic-mod.md`](../../sources/papers/sun_awesome_touch_2509_13126_hydrosoft-non-holonomic-hydroelastic-mod.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_touch_catalog.md`](../../sources/papers/sun_awesome_touch_catalog.md) — 列表总表
- [`sources/repos/awesome-touch.md`](../../sources/repos/awesome-touch.md)
- 论文：<https://arxiv.org/abs/2509.13126>
- [arXiv PDF](https://arxiv.org/pdf/2509.13126)：已通读方法部分（§III 问题设定、§IV 方法）；实验（§V）略读。

## 推荐继续阅读

- [Awesome Touch 仓库](https://github.com/sun254667/awesome-touch)
- [原文](https://arxiv.org/abs/2509.13126)
