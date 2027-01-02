---
type: entity
tags: [paper, curated-index, awesome-sim2real, longchao-sim2real]
status: complete
updated: 2027-01-02
arxiv: "2104.11213"
venue: "CVPR"
summary: "LongchaoDa AwesomeSim2Real 收录；分组 Robotics Benchmarks。 本页是清单索引，细节以原文为准。"
related:
  - ../entities/awesome-sim2real.md
  - ../overview/lc-awesome-sim2real-technology-map.md
  - ../concepts/sim2real.md
  - ../methods/reinforcement-learning.md
  - ../tasks/locomotion.md
  - ../tasks/manipulation.md
sources:
  - ../../sources/papers/lc_awesome_sim2real_2104_11213_manipulathor-a-framework-for-visual-obje.md
  - ../../sources/papers/lc_awesome_sim2real_catalog.md
  - ../../sources/repos/awesome-sim2real.md
original: ../../sources/papers/lc_awesome_sim2real_2104_11213_manipulathor-a-framework-for-visual-obje.md
authors:
  - "Kiana Ehsani"
  - "Winson Han"
  - "Alvaro Herrasti"
  - "Eli VanderBilt"
  - "Luca Weihs"
  - "Eric Kolve"
  - "Aniruddha Kembhavi"
  - "Roozbeh Mottaghi"
---

# ManipulaTHOR

**ManipulaTHOR: A Framework for Visual Object Manipulation** 收录于 [AwesomeSim2Real](https://github.com/LongchaoDa/AwesomeSim2Real) **第 086/139** 篇，分组 **Robotics Benchmarks**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2104.11213v1 作者元数据](https://arxiv.org/abs/2104.11213v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

LongchaoDa AwesomeSim2Real 收录；分组 Robotics Benchmarks。 本页是清单索引，细节以原文为准。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 仿真策略迁移到真机 |
| MDP | Markov Decision Process | 状态–动作–转移–奖励形式化 |
| DR | Domain Randomization | 域随机化 |
| FM | Foundation Model | 大模型/基础模型增强迁移 |

## 为什么重要

- LongchaoDa AwesomeSim2Real 收录；分组 Robotics Benchmarks。 本页是清单索引，细节以原文为准。
- 想横向对照同一分组的其他工作，可以从 [AwesomeSim2Real 技术地图](../overview/lc-awesome-sim2real-technology-map.md) 逐条展开。
- 顺着列表实体 [AwesomeSim2Real](../entities/awesome-sim2real.md) 与站内 Sim2Real 方法/任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart LR
  SIM["ManipulaTHOR 仿真器<br/>AI2-THOR + Unity + PhysX<br/>带机械臂的智能体"] --> IMG["第一视角 RGB / 深度<br/>I_t"]
  SIM --> DIST["臂末端到物体距离 d_arm<br/>臂末端到目标距离 d_goal"]
  IMG --> CNN["3 层卷积 + FC<br/>512 维视觉嵌入"]
  DIST --> FCD["2 层 FC + ReLU<br/>512 维位置嵌入"]
  CNN --> CAT["拼接"]
  FCD --> CAT
  CAT --> GRU["GRU 控制器<br/>隐状态 512"]
  GRU --> POL["策略：离散动作分布<br/>+ 价值估计 critic"]
  POL -->|采样动作| ACT["移动 / 转向 / 臂平移 / 臂旋转<br/>调臂高度 / pickup / done"]
  ACT --> SIM
  SIM --> RW["奖励 r_t：成功 10 + 抓取 5<br/>+ 臂到物体、物体到目标距离变化"]
  RW -->|DD-PPO 优化| GRU
```

图依据：论文 §3 ManipulaTHOR（臂与仿真器）、§4 ARMPOINTNAV 任务、§5 Model / Fig. 6（网络结构）与式 (1) 奖励；图中「奖励回到 GRU」表示 DD-PPO 对整个网络的优化，是对训练流程的概括。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 086/139 |
| 分组 | Robotics Benchmarks |
| 出处 | CVPR |
| 论文 | <https://arxiv.org/abs/2104.11213> |

## 核心机制（归纳）

### 策展导读要点

LongchaoDa AwesomeSim2Real 收录；分组 Robotics Benchmarks。 本页是清单索引，细节以原文为准。

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2104.11213) 为准。
- 横向对照请回到 [技术地图](../overview/lc-awesome-sim2real-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/lc-awesome-sim2real-technology-map.md) 的 **Robotics Benchmarks** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome 列表可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「ManipulaTHOR」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Robotics Benchmarks**；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 源码运行时序图

**不适用**：截至本次核查，未确认该论文公开发布了可独立运行且已检出审计的官方源码仓库（仅论文 PDF/项目页，或所列代码库为空/待发布/尚未检索审计）。

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

## 常见误区与局限

1. 不要把 Awesome 条目的分组标签当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- [机器人操作](../tasks/manipulation.md) — 延伸阅读，对照视觉条件的物体操作。
- 列表实体：[AwesomeSim2Real](../entities/awesome-sim2real.md)
- 技术地图：[AwesomeSim2Real 技术地图](../overview/lc-awesome-sim2real-technology-map.md)
- 方法/任务：[sim2real.md](../concepts/sim2real.md)、[locomotion.md](../tasks/locomotion.md)

## 参考来源

- [`sources/papers/lc_awesome_sim2real_2104_11213_manipulathor-a-framework-for-visual-obje.md`](../../sources/papers/lc_awesome_sim2real_2104_11213_manipulathor-a-framework-for-visual-obje.md) — 本条目策展摘录
- [`sources/papers/lc_awesome_sim2real_catalog.md`](../../sources/papers/lc_awesome_sim2real_catalog.md) — 列表总表
- [`sources/repos/awesome-sim2real.md`](../../sources/repos/awesome-sim2real.md)
- 论文：<https://arxiv.org/abs/2104.11213>
- [arXiv PDF](https://arxiv.org/pdf/2104.11213)：已通读方法部分（实验与附录以略读为准）：摘要、§1 引言、§3 ManipulaTHOR、§4 ARMPOINTNAV 任务与数据集、§5 模型；§6 实验以略读为准

## 推荐继续阅读

- [AwesomeSim2Real 仓库](https://github.com/LongchaoDa/AwesomeSim2Real)
- [原文](https://arxiv.org/abs/2104.11213)
