---
type: entity
tags: [paper, curated-index, awesome-real2sim2real, sun254667-r2s2r]
status: complete
updated: 2027-01-02
arxiv: "2505.01458"
venue: "arXiv 2025"
summary: "Examines how physics simulators address the sim-to-real gap by analyzing their properties overlooked in previous surveys. Analyzes features for navigation and manipulation tasks along with hardware requirements. Provides"
related:
  - ../entities/awesome-real2sim2real.md
  - ../overview/sun-awesome-r2s2r-technology-map.md
  - ../methods/reinforcement-learning.md
  - ../methods/crisp-real2sim.md
  - ../tasks/locomotion.md
  - ../tasks/manipulation.md
sources:
  - ../../sources/papers/sun_awesome_r2s2r_2505_01458_a-survey-of-robotic-navigation-and-manip.md
  - ../../sources/papers/sun_awesome_r2s2r_catalog.md
  - ../../sources/repos/awesome-real2sim2real.md
original: ../../sources/papers/sun_awesome_r2s2r_2505_01458_a-survey-of-robotic-navigation-and-manip.md
authors:
  - "Lik Hang Kenny Wong"
  - "Xueyang Kang"
  - "Kaixin Bai"
  - "Jianwei Zhang"
---

# A Survey of Robotic Navigation and Manipulation with Physics Simulators in th...

**A Survey of Robotic Navigation and Manipulation with Physics Simulators in the Era of Embodied AI** 收录于 [Awesome-Real2Sim2Real](https://github.com/sun254667/Awesome-Real2Sim2Real) **第 061/063** 篇，分组 **Surveys & Overvies**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2505.01458v3 作者元数据](https://arxiv.org/abs/2505.01458v3)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

Examines how physics simulators address the sim-to-real gap by analyzing their properties overlooked in previous surveys. Analyzes features for navigation and manipulation tasks along with hardware requirements. Provides a comprehensive overview of recent advancements in robotic navigation and manipulation in Embodi...

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 仿真策略迁移到真机 |
| Real2Sim | Real to Simulation | 真机数据重建/校准仿真 |
| R2S2R | Real2Sim2Real | 真机→仿真→真机闭环 |
| DR | Domain Randomization | 域随机化 |

## 为什么重要

- Examines how physics simulators address the sim-to-real gap by analyzing their properties overlooked in previous surveys. Analyzes features for navigation and manipulation tasks along with hardware requirements. Provides a comprehensive overview of recent advancements in robotic navigation and manipulation in Embodi...
- 想横向对照同一分组的其他工作，可以从 [Awesome-Real2Sim2Real 技术地图](../overview/sun-awesome-r2s2r-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome-Real2Sim2Real](../entities/awesome-real2sim2real.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    ROOT["综述范围（Fig. 1：任务、模拟器、数据集、指标、方法）"]
    ROOT --> GAP["§1.1 Sim-to-Real：perception gap 与 action-dynamics gap；缓解：calibration / explicit modeling、randomization、transfer-oriented policy learning"]
    ROOT --> NAV["§2 Navigation"]
    ROOT --> MAN["§3 Manipulation"]
    NAV --> N1["§2.1 Physics Engines and Simulators：Indoor / Outdoor 等"]
    NAV --> N2["§2.2 Benchmark Datasets and Environments：Goal-Driven / Task-Driven Navigation"]
    NAV --> N3["§2.3 Evaluation Metrics"]
    NAV --> N4["§2.4 Methods：Explicit Memory / Implicit Memory"]
    MAN --> M1["§3.1 Manipulation Tasks：Grasping / Deformable Object / Dexterous / Mobile Manipulation（按复杂度与自由度排序，Fig. 6）"]
    MAN --> M2["§3.2 Physics Engines and Simulators：General-Purpose / Classical / Differentiable"]
    MAN --> M3["§3.3 Benchmark Datasets：Rigid Object / Deformable Object 等基准"]
    MAN --> M4["§3.4 Methods：Sensing Modalities / Policy Learning"]
    NAV --> DISC["§4 Discussion：4.1 导航与操作的统一 / 4.2 Error Analysis（模拟器相关常见失败）/ 4.3 Future Directions"]
    MAN --> DISC
```

图依据：综述分类体系图（论文 Fig. 1 的 Survey taxonomy，辅以 §1.1 sim-to-real 缺口分类与 §4 讨论结构）：论文 Fig. 1、§1.1、§2–§4 标题。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 061/063 |
| 分组 | Surveys & Overvies |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2505.01458> |

## 核心机制（归纳）

### 策展导读要点

Examines how physics simulators address the sim-to-real gap by analyzing their properties overlooked in previous surveys. Analyzes features for navigation and manipulation tasks along with hardware requirements. Provides a comprehensive overview of recent advancements in robotic navigation and manipulation in Embodi...

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2505.01458) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-r2s2r-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-r2s2r-technology-map.md) 的 **Surveys & Overvies** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「A Survey of Robotic Navigation and Manipulation with Physics Simulators in th...」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Surveys & Overvies**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **综述类导航与操作分类索引使用**：作为面向基础模型时代的机器人导航与操作综述（`arXiv:2505.01458`），宜将其作为 Real2Sim2Real 与 VLA 评测口径核对目录；工程实现需跳转各具体工作源码节点（综述本身无统一可运行代码仓）。

## 源码运行时序图

> 不适用：本条目为基于 `arXiv:2505.01458` 的综述类论文实体节点，无单一可运行官方代码仓库或主执行入口可供绘制运行时序图。

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome-Real2Sim2Real](../entities/awesome-real2sim2real.md)
- 技术地图：[Awesome-Real2Sim2Real 技术地图](../overview/sun-awesome-r2s2r-technology-map.md)
- 方法/任务：[reinforcement-learning.md](../methods/reinforcement-learning.md)、[locomotion.md](../tasks/locomotion.md)

## 参考来源

- [`sources/papers/sun_awesome_r2s2r_2505_01458_a-survey-of-robotic-navigation-and-manip.md`](../../sources/papers/sun_awesome_r2s2r_2505_01458_a-survey-of-robotic-navigation-and-manip.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_r2s2r_catalog.md`](../../sources/papers/sun_awesome_r2s2r_catalog.md) — 列表总表
- [`sources/repos/awesome-real2sim2real.md`](../../sources/repos/awesome-real2sim2real.md)
- 论文：<https://arxiv.org/abs/2505.01458>
- [arXiv PDF](https://arxiv.org/pdf/2505.01458)：已通读方法部分（实验与附录以略读为准）：摘要、§1（含 §1.1、Fig. 1）、§2–§4 各小节标题与开头段；表格、基准对比与参考文献以略读为准

## 推荐继续阅读

- [Awesome-Real2Sim2Real 仓库](https://github.com/sun254667/Awesome-Real2Sim2Real)
- [原文](https://arxiv.org/abs/2505.01458)
