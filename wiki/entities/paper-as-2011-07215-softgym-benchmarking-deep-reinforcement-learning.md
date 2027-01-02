---
type: entity
tags: [paper, curated-index, awesome-sim2real, longchao-sim2real]
status: complete
updated: 2027-01-02
arxiv: "2011.07215"
venue: "CoRL"
summary: "LongchaoDa AwesomeSim2Real 收录；分组 Robotics Environments。 本页是清单索引，细节以原文为准。"
related:
  - ../entities/awesome-sim2real.md
  - ../overview/lc-awesome-sim2real-technology-map.md
  - ../concepts/sim2real.md
  - ../methods/reinforcement-learning.md
  - ../tasks/locomotion.md
  - ../tasks/manipulation.md
sources:
  - ../../sources/papers/lc_awesome_sim2real_2011_07215_softgym-benchmarking-deep-reinforcement.md
  - ../../sources/papers/lc_awesome_sim2real_catalog.md
  - ../../sources/repos/awesome-sim2real.md
original: ../../sources/papers/lc_awesome_sim2real_2011_07215_softgym-benchmarking-deep-reinforcement.md
authors:
  - "Xingyu Lin"
  - "Yufei Wang"
  - "Jake Olkin"
  - "David Held"
---

# SoftGym

**SoftGym: Benchmarking Deep Reinforcement Learning for Deformable Object Manipulation** 收录于 [AwesomeSim2Real](https://github.com/LongchaoDa/AwesomeSim2Real) **第 100/139** 篇，分组 **Robotics Environments**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2011.07215v2 作者元数据](https://arxiv.org/abs/2011.07215v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

LongchaoDa AwesomeSim2Real 收录；分组 Robotics Environments。 本页是清单索引，细节以原文为准。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 仿真策略迁移到真机 |
| MDP | Markov Decision Process | 状态–动作–转移–奖励形式化 |
| DR | Domain Randomization | 域随机化 |
| FM | Foundation Model | 大模型/基础模型增强迁移 |

## 为什么重要

- LongchaoDa AwesomeSim2Real 收录；分组 Robotics Environments。 本页是清单索引，细节以原文为准。
- 想横向对照同一分组的其他工作，可以从 [AwesomeSim2Real 技术地图](../overview/lc-awesome-sim2real-technology-map.md) 逐条展开。
- 顺着列表实体 [AwesomeSim2Real](../entities/awesome-sim2real.md) 与站内 Sim2Real 方法/任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    FLEX["§3 NVIDIA FleX 基于位置的粒子动力学<br/>绳: 相邻粒子弹簧 / 布: 粒子网格, 拉伸 + 弯曲 + 自碰撞约束 / 流体: 恒密度约束"] --> SG["SoftGym: 开源基准, OpenAI Gym API + Python 接口"]
    SG --> MED["SoftGym-Medium 6 任务<br/>TransportWater / PourWater / StraightenRope / SpreadCloth / FoldCloth / DropCloth"]
    SG --> HARD["SoftGym-Hard 4 任务<br/>PourWaterAmount / FoldCrumpledCloth / DropFoldCloth / RopeConfiguration"]
    SG --> ROB["SoftGym-Robot: Sawyer 或 Franka 机器人, 末端笛卡尔控制"]
    MED --> ACT["抽象动作空间: 绳 / 布用 picker 球体 dx dy dz 加激活位 p; 流体直接驱动杯子"]
    HARD --> ACT
    ACT --> SETUP["§6.1 评测设置: 每任务预采样 1000 个变体, 800 训练 / 200 评测<br/>性能按下界 不作为策略 与上界归一化, 5 个随机种子取中位数"]
    SETUP --> METH["§5 被评方法, 按观测假设分组<br/>Dynamics Oracle: CEM + MPC / State Oracle: Full State, Reduced State, 均用 SAC / 图像观测: CURL-SAC, DrQ, PlaNet, 另有 Wu et al."]
    METH --> ANA1["§6.2 SoftGym-Medium 基准结果"]
    METH --> ANA2["§6.3 PlaNet 开环预测: 分析图像方法为何困难"]
    ACT --> ANA3["§6.4 Reality gap: 布料 pick-and-place 在仿真与 Sawyer 真机上对比"]
```

图依据：基准构建与评测协议图，论文 §3、§4（Action Space / Tasks）、§5 Methods Evaluated、§6.1-6.4、Fig. 1。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 100/139 |
| 分组 | Robotics Environments |
| 出处 | CoRL |
| 论文 | <https://arxiv.org/abs/2011.07215> |

## 核心机制（归纳）

### 策展导读要点

LongchaoDa AwesomeSim2Real 收录；分组 Robotics Environments。 本页是清单索引，细节以原文为准。

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2011.07215) 为准。
- 横向对照请回到 [技术地图](../overview/lc-awesome-sim2real-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/lc-awesome-sim2real-technology-map.md) 的 **Robotics Environments** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome 列表可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「SoftGym」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Robotics Environments**；本页不自行推导新结论。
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

- [强化学习](../methods/reinforcement-learning.md) — 延伸阅读，理解策略优化、奖励与部署时延问题。
- 列表实体：[AwesomeSim2Real](../entities/awesome-sim2real.md)
- 技术地图：[AwesomeSim2Real 技术地图](../overview/lc-awesome-sim2real-technology-map.md)
- 方法/任务：[sim2real.md](../concepts/sim2real.md)、[locomotion.md](../tasks/locomotion.md)

## 参考来源

- [`sources/papers/lc_awesome_sim2real_2011_07215_softgym-benchmarking-deep-reinforcement.md`](../../sources/papers/lc_awesome_sim2real_2011_07215_softgym-benchmarking-deep-reinforcement.md) — 本条目策展摘录
- [`sources/papers/lc_awesome_sim2real_catalog.md`](../../sources/papers/lc_awesome_sim2real_catalog.md) — 列表总表
- [`sources/repos/awesome-sim2real.md`](../../sources/repos/awesome-sim2real.md)
- 论文：<https://arxiv.org/abs/2011.07215>
- [arXiv PDF](https://arxiv.org/pdf/2011.07215)：已通读 §1 引言、§3 FleX 背景、§4 SoftGym 动作空间与任务、§5 被评方法、§6 实验设置与分析（§6.2 的结果图 Fig. 2 略读）、§7 结论；§2 相关工作与附录未读

## 推荐继续阅读

- [AwesomeSim2Real 仓库](https://github.com/LongchaoDa/AwesomeSim2Real)
- [原文](https://arxiv.org/abs/2011.07215)
