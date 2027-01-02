---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2401.08553"
venue: "The International Journal of Robotics Research"
summary: "RCL Awesome WAM 清单收录（Benchmarks & simulators）；细节以原文 PDF / 项目页为准。"
original: ../../sources/papers/rcl_awesome_wam_2401_08553_fmb-a-functional-manipulation-benchmark.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2401_08553_fmb-a-functional-manipulation-benchmark.md
  - ../../sources/papers/rcl_awesome_wam_catalog.md
  - ../../sources/repos/awesome-world-action-models-rcl.md
related:
  - paper-rcl-wam-robot-learning-control-survey.md
  - ../overview/rcl-awesome-wam-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
authors:
  - "Jianlan Luo"
  - "Charles Xu"
  - "Fangchen Liu"
  - "Liam Tan"
  - "Zipeng Lin"
  - "Jeffrey Wu"
  - "Pieter Abbeel"
  - "Sergey Levine"
institutions: [berkeley]
---

# FMB

**FMB: A functional manipulation benchmark for generalizable robotic learning** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 020/564** 篇，分组 **Benchmarks & simulators**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2401.08553v3 作者元数据](https://arxiv.org/abs/2401.08553v3)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

> 机构署名复核（2027-01-02）：[arXiv:2401.08553v3 同版本原文署名区](https://arxiv.org/html/2401.08553v3)，核对论文标题；明确匹配的已注册机构：University of California, Berkeley。仅归一正式署名，不从邮箱、经费、产品名推断；未核定其他机构与逐作者关系。

## 一句话定义

RCL Awesome WAM 清单收录（Benchmarks & simulators）；细节以原文 PDF / 项目页为准。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- RCL Awesome WAM 清单收录（Benchmarks & simulators）；细节以原文 PDF / 项目页为准。
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
  OBS["多路 RGB / 深度图像"] --> ENC["权重共享 ResNet-34 编码器\n分别编码每个视角"]
  PROP["本体感知\n末端位姿 / 速度 / 力-力矩"] --> PROJ["线性投影 (Transformer 版为 MLP 分词)"]
  IDS["可选条件: 物体 ID / 技能 ID (one-hot)"] --> HEAD
  ENC --> CAT["特征拼接"]
  PROJ --> CAT
  CAT --> HEAD["策略头\nResNet 版: MLP 高斯策略\nTransformer 版: 解码器式自注意力 + FiLM 条件"]
  HEAD --> ACT["动作: 6D 末端速度 twist + 夹爪开合二值量"]
  ACT --> TASK["在 FMB 任务上评测\n(抓取 / 重定位 / 装配 与多阶段任务)"]
  subgraph HIER["多阶段任务的三种策略组合 (Fig. 13)"]
    H1["无条件策略: 端到端训练整个任务"] --- H2["技能条件策略: 人工给出技能 ID，一个策略"]
    H2 --- H3["每个技能一个策略: 人工逐步选择"]
  end
  TASK -.-> HIER
```

图依据：论文 §4 中的模仿学习策略描述（Fig. 9 ResNet / Transformer 基线架构）与长时序任务的技能组合（Fig. 13）；本页论文本身是基准，图仅画其自述的基线策略，不涉及基准数据采集流程。

## 核心机制（归纳）

### 策展导读要点

RCL Awesome WAM 清单收录（Benchmarks & simulators）；细节以原文 PDF / 项目页为准。

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 020/564 |
| 分组 | Benchmarks & simulators |
| 出处 | The International Journal of Robotics Research |
| 论文 | <https://journals.sagepub.com/doi/10.1177/02783649241276017> |
| 子类 / 象限 | 机器人操作基准 · 泛化评测 · 不适用 |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://journals.sagepub.com/doi/10.1177/02783649241276017) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **Benchmarks & simulators** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「FMB」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Benchmarks & simulators**，以及 Contribution 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 常见误区与局限

1. 不要把 Awesome 条目的 Contribution 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World-Action Models（RCL）](paper-rcl-wam-robot-learning-control-survey.md)
- 技术地图：[RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/rcl_awesome_wam_2401_08553_fmb-a-functional-manipulation-benchmark.md`](../../sources/papers/rcl_awesome_wam_2401_08553_fmb-a-functional-manipulation-benchmark.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://journals.sagepub.com/doi/10.1177/02783649241276017>
- [arXiv PDF](https://arxiv.org/pdf/2401.08553)：已通读方法部分（实验与附录以略读为准）：§4 模仿学习基线与技能组合（Fig. 9、Fig. 13）；基准任务设计、数据采集与实验结果仅略读

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://journals.sagepub.com/doi/10.1177/02783649241276017)
