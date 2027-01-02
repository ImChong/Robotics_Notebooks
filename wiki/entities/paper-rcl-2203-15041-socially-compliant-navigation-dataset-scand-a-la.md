---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2203.15041"
venue: "IEEE Robotics and Automation Letters"
summary: "RCL Awesome WAM 清单收录（Datasets）；细节以原文 PDF / 项目页为准。"
original: ../../sources/papers/rcl_awesome_wam_2203_15041_socially-compliant-navigation-dataset-sc.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2203_15041_socially-compliant-navigation-dataset-sc.md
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
  - "Haresh Karnan"
  - "Anirudh Nair"
  - "Xuesu Xiao"
  - "Garrett Warnell"
  - "Soeren Pirk"
  - "Alexander Toshev"
  - "Justin Hart"
  - "Joydeep Biswas"
  - "Peter Stone"
institutions: [ut-austin, sony]
---

# Socially Compliant Navigation Dataset (SCAND)

**Socially Compliant Navigation Dataset (SCAND): A Large-Scale Dataset of Demonstrations for Social Navigation** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 124/564** 篇，分组 **Datasets**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2203.15041v2 作者元数据](https://arxiv.org/abs/2203.15041v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

> 机构署名复核（2027-01-02）：[arXiv:2203.15041v2 同版本原文署名区](https://arxiv.org/html/2203.15041v2)，核对论文标题；明确匹配的已注册机构：University of Texas at Austin、Sony AI。仅归一正式署名，不从邮箱、经费、产品名推断；未核定其他机构与逐作者关系。

## 一句话定义

RCL Awesome WAM 清单收录（Datasets）；细节以原文 PDF / 项目页为准。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- RCL Awesome WAM 清单收录（Datasets）；细节以原文 PDF / 项目页为准。
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    A["§III-A 数据采集<br/>4 位 human demonstrator 用 joystick 遥操作<br/>Boston Dynamics Spot 与 Clearpath Jackal 两种机器人<br/>UT Austin 校园室内外, 演示者始终走在机器人后方约 2m"] --> B["多模态数据流 (rosbag)<br/>3D lidar / joystick 命令 / odometry / RGB 与 inertial<br/>(不提供人体检测或跟踪标注)"]
    B --> C["§III-B 标注<br/>每条 trajectory 标注发生的 social interactions<br/>标签取自 12 个预定义标签 (Table II)<br/>如 Against Traffic / With Traffic / Street Crossing / Narrow Doorway"]
    C --> D["SCAND 数据集: 138 条 trajectories, 8.7 小时, 25 miles"]
    D --> E["§IV 分析 (基于 Spot 数据)"]
    E --> Q1["Q1 是否存在多种社交导航策略?<br/>Demonstrator Classification: 10 秒观测序列 → 分类演示者"]
    E --> Q2["Q2 能否学习 local 与 global planner?<br/>BC imitation learning: 共享观测表征 + global plan head + local planner head<br/>global: 与 move_base 路径比较 Hausdorff distance; local: 真机用户研究 (static/dynamic 场景问卷)"]
    D --> SP["Spot 轨迹提供 75%-25% train-test 划分"]
    D --> UC["§V Anticipated Use Cases"]
```

图依据：数据采集与标注流程图，论文 §III-A Collecting Data、§III-B Labeled Annotations（Fig. 3、Table II）、§IV Analysis（Fig. 4–6）、§V Anticipated Use Cases。

## 核心机制（归纳）

### 策展导读要点

RCL Awesome WAM 清单收录（Datasets）；细节以原文 PDF / 项目页为准。

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 124/564 |
| 分组 | Datasets |
| 出处 | IEEE Robotics and Automation Letters |
| 论文 | <https://ieeexplore.ieee.org/document/9799755/> |
| 子类 / 象限 | 导航与驾驶示范数据 · 多传感器与空间标注 · 不适用 |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://ieeexplore.ieee.org/document/9799755/) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **Datasets** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Socially Compliant Navigation Dataset (SCAND)」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Datasets**，以及 Contribution 点出的问题设定；本页不自行推导新结论。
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

- [`sources/papers/rcl_awesome_wam_2203_15041_socially-compliant-navigation-dataset-sc.md`](../../sources/papers/rcl_awesome_wam_2203_15041_socially-compliant-navigation-dataset-sc.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://ieeexplore.ieee.org/document/9799755/>
- [arXiv PDF](https://arxiv.org/pdf/2203.15041)：已通读 §I Introduction、§II Related Work、§III Data Collection Procedure、§IV Analysis、§VI Conclusion；§V Anticipated Use Cases 与附加细节以略读为准

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://ieeexplore.ieee.org/document/9799755/)
