---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2026-12-08
arxiv: "2507.05331"
venue: "Science Robotics"
summary: "RCL Awesome WAM 清单收录（VLA）；细节以原文 PDF / 项目页为准。"
related:
  - paper-rcl-wam-robot-learning-control-survey.md
  - ../overview/rcl-awesome-wam-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2507_05331_a-careful-examination-of-large-behavior.md
  - ../../sources/papers/rcl_awesome_wam_catalog.md
  - ../../sources/repos/awesome-world-action-models-rcl.md
  - ../../sources/papers/rcl-2507-05331-a-careful-examination-of-large-behavior-models-f_arxiv_2507_05331.md
  - ../../sources/sites/rcl-2507-05331-a-careful-examination-of-large-behavior-models-f-project.md
original:
  - ../../sources/papers/rcl-2507-05331-a-careful-examination-of-large-behavior-models-f_arxiv_2507_05331.md
---

# A Careful Examination of Large Behavior Models for Multitask Dexterous Manipu...

**A Careful Examination of Large Behavior Models for Multitask Dexterous Manipulation** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 223/564** 篇，分组 **VLA**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

RCL Awesome WAM 清单收录（VLA）；细节以原文 PDF / 项目页为准。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- RCL Awesome WAM 清单收录（VLA）；细节以原文 PDF / 项目页为准。
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    D["预训练数据 Ramen（约 1695 小时）<br/>TRI-Ramen（真机 / 仿真 / UMI）+ 外部数据 OXE-Ramen"] --> PT["预训练 LBM（全数据混合，48k 步）"]
    PT --> FT["在单任务示范上微调<br/>（真机 30k 步 / 仿真 10k 步）"]
    SC["对照：单任务从零训练的策略"] --> EV
    FT --> EV["评估：仿真 + 真机盲测 A/B<br/>rubric 评分 + 统计分析"]
    subgraph POL["LBM 策略（Diffusion Transformer）"]
        IM["多相机图像 → 预训练 CLIP ViT CLS token"] --> CAT
        LG["任务语言 → CLIP 文本编码器 + 投影层"] --> CAT
        PR["本体感觉 proprioception"] --> CAT["拼接两个观测时间步特征"]
        CAT --> DIT["DiT（8 个 block，adaLN 条件化）<br/>+ 扩散步 k 的编码"]
        DIT --> ACT["DDIM 去噪：输出 16 步 × 20 维动作"]
        ACT --> EXE["10 Hz 部署：执行前 8 步后重新规划"]
    end
    PT -.-> POL
```

图依据：论文 §I、§IV-A（评估协议）、§IV-B（LBM 架构 / Fig.9 / 训练与部署）、§IV-D（预训练数据）

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 223/564 |
| 分组 | VLA |
| 出处 | Science Robotics |
| 论文 | <https://doi.org/10.1126/scirobotics.aea6201> |
| 子类 / 象限 | 扩散与流匹配VLA · 不适用 |

## 核心机制（归纳）

### 策展导读要点

RCL Awesome WAM 清单收录（VLA）；细节以原文 PDF / 项目页为准。

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://doi.org/10.1126/scirobotics.aea6201) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **VLA** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「A Careful Examination of Large Behavior Models for Multitask Dexterous Manipu...」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **VLA**，以及 Contribution 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 原文核对

图 5 的真机早餐布置中，使用 15% 任务数据微调优于用全部数据训练的单任务基线。作者披露预训练归一化误用，图 S21 的修正复核只覆盖已见仿真任务，在分布偏移时改善总体表现。置信区间对应各个检查点的评测波动。

[2507.05331v1 PDF](https://arxiv.org/pdf/2507.05331v1) 的§§III–V，预训练、调参与分布偏移评估。LBM 扩展扩散策略至多任务，作者对比从头训练、预训练与微调，并单独检查未见任务和不同程度的分布变化。详见[原文归档](../../sources/papers/rcl-2507-05331-a-careful-examination-of-large-behavior-models-f_arxiv_2507_05331.md)。

## 源码运行时序图

**待核对**。作者项目页展示评测与数据来源。论文引用的 RoboVerse 属于独立基准，未核实实际 LBM 训练和评估入口。

> 核对依据（2026-12-08）：<https://toyotaresearchinstitute.github.io/lbm1/>、<https://arxiv.org/abs/2507.05331v1>。

## 工程实践

比较时对齐预训练和后训练样本、评估本体及扰动类型。RoboVerse 链接是外部对照基准。

## 常见误区与局限

1. 不要把 Awesome 条目的 Contribution 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World-Action Models（RCL）](paper-rcl-wam-robot-learning-control-survey.md)
- 技术地图：[RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [官方项目页与开放状态](../../sources/sites/rcl-2507-05331-a-careful-examination-of-large-behavior-models-f-project.md)
- [原文归档](../../sources/papers/rcl-2507-05331-a-careful-examination-of-large-behavior-models-f_arxiv_2507_05331.md)
- [`sources/papers/rcl_awesome_wam_2507_05331_a-careful-examination-of-large-behavior.md`](../../sources/papers/rcl_awesome_wam_2507_05331_a-careful-examination-of-large-behavior.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://doi.org/10.1126/scirobotics.aea6201>
- [arXiv PDF](https://arxiv.org/pdf/2507.05331)：已通读方法部分（实验与附录以略读为准）：§I 引言、§IV-A 评估协议（开头）、§IV-B 大行为模型、§IV-D 预训练数据（开头）

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://doi.org/10.1126/scirobotics.aea6201)
