---
type: entity
tags: [paper, curated-index, awesome-real2sim2real, sun254667-r2s2r]
status: complete
updated: 2027-01-02
arxiv: "2512.17853"
venue: "arXiv 2025"
summary: "Introduces three AnyTask agents for generating expert demonstrations, trains behavior cloning policies on generated data, validates them in simulation, and deploys them directly on real robot hardware"
related:
  - ../entities/awesome-real2sim2real.md
  - ../overview/sun-awesome-r2s2r-technology-map.md
  - ../methods/reinforcement-learning.md
  - ../methods/crisp-real2sim.md
  - ../tasks/locomotion.md
  - ../tasks/manipulation.md
sources:
  - ../../sources/papers/sun_awesome_r2s2r_2512_17853_anytask-an-automated-task-and-data-gener.md
  - ../../sources/papers/sun_awesome_r2s2r_catalog.md
  - ../../sources/repos/awesome-real2sim2real.md
original: ../../sources/papers/sun_awesome_r2s2r_2512_17853_anytask-an-automated-task-and-data-gener.md
authors:
  - "Ran Gong"
  - "Xiaohan Zhang"
  - "Jinghuan Shang"
  - "Maria Vittoria Minniti"
  - "Jigarkumar Patel"
  - "Kausik Sivakumar"
  - "Valerio Pepe"
  - "Riedana Yan"
  - "Ahmet Gundogdu"
  - "Ivan Kapelyukh"
  - "Ali Abbas"
  - "Xiaoqiang Yan"
  - "Harsh Patel"
  - "Laura Herlant"
  - "Karl Schmeckpeper"
---

# AnyTask

**AnyTask: An Automated Task and Data Generation Framework for Advancing Sim-to-Real Policy Learning** 收录于 [Awesome-Real2Sim2Real](https://github.com/sun254667/Awesome-Real2Sim2Real) **第 054/063** 篇，分组 **Benchmarks Simulators & Datasets**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2512.17853v3 作者元数据](https://arxiv.org/abs/2512.17853v3)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

Introduces three AnyTask agents for generating expert demonstrations, trains behavior cloning policies on generated data, validates them in simulation, and deploys them directly on real robot hardware

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 仿真策略迁移到真机 |
| Real2Sim | Real to Simulation | 真机数据重建/校准仿真 |
| R2S2R | Real2Sim2Real | 真机→仿真→真机闭环 |
| DR | Domain Randomization | 域随机化 |

## 为什么重要

- Introduces three AnyTask agents for generating expert demonstrations, trains behavior cloning policies on generated data, validates them in simulation, and deploys them directly on real robot hardware
- 想横向对照同一分组的其他工作，可以从 [Awesome-Real2Sim2Real 技术地图](../overview/sun-awesome-r2s2r-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome-Real2Sim2Real](../entities/awesome-real2sim2real.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    DB["物体数据库：VLM 多视角标注 +<br/>Sentence-T5 嵌入 + faiss 检索"] --> TG
    HL["人工给出的任务族、机器人规格、工作空间约束"] --> TG["任务生成器 LLM<br/>物体驱动 或 任务驱动的物体提议"]
    TG --> SG["仿真生成器 LLM：生成 IsaacLab 代码<br/>check_success 先生成，再生成 reset、compose_state、reward_function、scripted_policy"]
    SG --> AG
    subgraph AG["AnyTask 专家 Agent"]
        VIPR["ViPR：LLM 任务运动规划程序<br/>K 路并行 rollout + VLM 反馈迭代修正"]
        EUR["ViPR-Eureka：LLM 奖励迭代 + 网格接触采样"]
        VRL["ViPR-RL：运动规划 + 训练好的 RL 技能"]
    end
    AG --> COL["状态策略并行 rollout，仅保留成功轨迹"]
    COL --> REP["状态/动作回放，渲染视觉数据 + 稠密语言标注"]
    REP --> BC["行为克隆训练视觉运动策略"]
    BC --> SIMV["仿真验证 → 零样本部署真机"]
```

图依据：论文 §III AnyTask（Object Database、Task Generator、Simulation Generator、Dense Annotation）、§IV 三类 Agent、§V 基础设施。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 054/063 |
| 分组 | Benchmarks Simulators & Datasets |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2512.17853> |

## 核心机制（归纳）

### 策展导读要点

Introduces three AnyTask agents for generating expert demonstrations, trains behavior cloning policies on generated data, validates them in simulation, and deploys them directly on real robot hardware

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2512.17853) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-r2s2r-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-r2s2r-technology-map.md) 的 **Benchmarks Simulators & Datasets** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「AnyTask」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Benchmarks Simulators & Datasets**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **VLM 辅助任务与成功判据自动化生成**：依据 `arXiv:2512.17853`（RA-L 接收版本），AnyTask 让 VLM 仅生成 `compose_state()`、`reset()` 与 `check_success()` 等状态与任务—运动规划谓词并迭代自检代码可运行性，大幅缩短面向 Sim-to-Real 的仿真数据扩展周期（清单未绑定源码仓）。

## 源码运行时序图

> 不适用：本条目为基于 `arXiv:2512.17853` 的论文实体节点，清单元数据未绑定可运行官方源码仓库，无源码入口可供绘制运行时序图。

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome-Real2Sim2Real](../entities/awesome-real2sim2real.md)
- 技术地图：[Awesome-Real2Sim2Real 技术地图](../overview/sun-awesome-r2s2r-technology-map.md)
- 方法/任务：[reinforcement-learning.md](../methods/reinforcement-learning.md)、[locomotion.md](../tasks/locomotion.md)

## 参考来源

- [`sources/papers/sun_awesome_r2s2r_2512_17853_anytask-an-automated-task-and-data-gener.md`](../../sources/papers/sun_awesome_r2s2r_2512_17853_anytask-an-automated-task-and-data-gener.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_r2s2r_catalog.md`](../../sources/papers/sun_awesome_r2s2r_catalog.md) — 列表总表
- [`sources/repos/awesome-real2sim2real.md`](../../sources/repos/awesome-real2sim2real.md)
- 论文：<https://arxiv.org/abs/2512.17853>
- [arXiv PDF](https://arxiv.org/pdf/2512.17853)：已通读方法部分（实验与附录以略读为准）：摘要、§III–§V（框架、Agent、基础设施）；§VI 实验为略读

## 推荐继续阅读

- [Awesome-Real2Sim2Real 仓库](https://github.com/sun254667/Awesome-Real2Sim2Real)
- [原文](https://arxiv.org/abs/2512.17853)
