---
type: entity
tags: [paper, curated-index, awesome-affordance-learning, affordance-learning, embodied-ai]
status: complete
updated: 2027-01-02
project_id: aff-rekep-spatio-temporal-reasoning-of-relational-keypoint-c
arxiv: "2409.01652"
venue: "CoRL 2024"
summary: "CoRL 2024 的 affordance 论文，清单分组：Action（Architecture: Hierarchical model；Affordance Usage: explicit；Action Subcategory: Hierarchical affordance-to-action）。"
related:
  - ../entities/paper-affordance-learning-embodied-ai-survey.md
  - ../overview/affordance-awesome-technology-map.md
  - ../tasks/manipulation.md
  - ../methods/imitation-learning.md
sources:
  - ../../sources/papers/affordance_awesome_rekep-spatio-temporal-reasoning-of-relational-keypoint-c.md
  - ../../sources/papers/affordance_awesome_catalog.md
  - ../../sources/repos/awesome-affordance-learning.md
  - ../../sources/repos/rekep-robot.md
original:
  - ../../sources/papers/affordance_awesome_rekep-spatio-temporal-reasoning-of-relational-keypoint-c.md
authors:
  - "Wenlong Huang"
  - "Chen Wang"
  - "Yunzhu Li"
  - "Ruohan Zhang"
  - "Li Fei-Fei"
institutions: [stanford, columbia]
---

# ReKep

**ReKep: Spatio-Temporal Reasoning of Relational Keypoint Constraints for Robotic Manipulation**（CoRL 2024）收录于 [Awesome-Affordance-Learning](https://github.com/hq-King/Awesome-Affordance-Learning)，属于具身 AI affordance 学习综述的配套论文清单。本页是 **清单索引**：给出它在综述分类里的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2409.01652v2 作者元数据](https://arxiv.org/abs/2409.01652v2)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2409.01652v2) 中明确匹配的已注册机构：Stanford University、Columbia University。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

ReKep: Spatio-Temporal Reasoning of Relational Keypoint Constraints for Robotic Manipulation——在清单中归入 **Action（Architecture: Hierarchical model；Affordance Usage: explicit；Action Subcategory: Hierarchical affordance-to-action）**（清单未附方法摘要；方法流程见「流程总览」，贡献概括以原文为准）。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Affordance | Action possibility (Gibson) | 环境/物体对 agent 提供的可交互机会 |
| HOI | Human-Object Interaction | 人–物交互，常作 affordance 监督来源 |
| VLM | Vision-Language Model | 视觉–语言模型，用于 affordance 推理与接地 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |

## 为什么重要

- 综述把 affordance 学习拆成感知、推理、引导动作三段（见 [综述实体页](../entities/paper-affordance-learning-embodied-ai-survey.md)），本条目是其中一段的代表文献之一。
- 可顺着 [技术地图](../overview/affordance-awesome-technology-map.md) 的同分组条目横向阅读同方向工作。

## 流程总览

```mermaid
flowchart TD
  IN["输入：RGB-D 观测 + 自由形式语言指令"]
  KP["关键点提议：DINOv2 逐 patch 特征上采样 + SAM 掩码，逐掩码 k-means（k=5）取聚类中心，经标定 RGB-D 投影到 3D 并滤除 8cm 内重复点"]
  VLM["GPT-4o 视觉提示：关键点编号叠加到图像，生成阶段数及每阶段的 ReKep（Python 函数）"]
  C["每阶段 N 个：子目标约束 C_sub-goal 与路径约束 C_path"]
  TRK["3D 关键点跟踪（20 Hz）提供当前关键点位置"]
  SUB["子目标问题：求当前阶段末端位姿 e_gi"]
  PATH["路径问题：求从当前位姿到子目标的轨迹（含碰撞、可达性等辅助代价）"]
  EXE["执行末端动作（约 10 Hz 重新求解）"]
  NEXT["距子目标小于容差 ε 则进入下一阶段"]
  BT["若 C_path 被违反：回溯到满足约束的先前阶段"]
  IN --> KP
  KP --> VLM
  IN --> VLM
  VLM --> C
  C --> SUB
  TRK --> SUB
  SUB --> PATH
  TRK --> PATH
  PATH --> EXE
  EXE --> NEXT
  NEXT --> SUB
  EXE --> BT
  BT --> SUB
```

图依据：论文 §3.1–3.4 与 Fig. 2（「进入下一阶段」「回溯到先前阶段」两条回边来自 §3.3 正文；未读 Algorithm 1 伪代码）。

## 核心信息

| 字段 | 内容 |
|------|------|
| 出处 | CoRL 2024 |
| 方法名（清单标注） | ReKep |
| 分组 1 | Action · Architecture: Hierarchical model；Affordance Usage: explicit；Action Subcategory: Hierarchical affordance-to-action |
| 论文 | <https://arxiv.org/abs/2409.01652> |

## 核心机制（归纳）

清单只给出标题、出处与分类标签，没有方法摘要；方法流程见上方「流程总览」（依据论文方法部分），其余机制与实验请读 [原文](https://arxiv.org/abs/2409.01652)。

## 评测与指标

- 本页没有搬运原文的 benchmark 与实机指标；评测口径以 [原文](https://arxiv.org/abs/2409.01652) 为准。
- 综述本身不提供跨论文性能排名（见 [综述实体页](../entities/paper-affordance-learning-embodied-ai-survey.md)），不同设置下的数字不可直接比较。

## 与其他工作对比

- 本页不做与具体基线的数值对比；同分组横向对照见 [技术地图](../overview/affordance-awesome-technology-map.md)。
- 若站内另有这篇的深读页，以那一页为准。

## 结论

**本页只提供「ReKep」在 affordance 综述清单中的坐标与原文入口，不能替代原文。**

- 可确证的有标题、出处与分类标签，以及「流程总览」所述方法流程（依据论文方法部分）；实验结果未经本页核实。
- 开源状态清单未标注，入库时未打开项目页核查，复现前请自行确认。
- 要深读：从原文入手，再回综述实体页对照 perception → reasoning → action 的位置。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant U as 任务指令
  participant M as perform_task
  participant K as 关键点与约束
  participant S as 子目标与路径求解器
  participant E as 仿真环境
  U->>M: 提供语言目标
  M->>K: 检测关键点并生成约束目录
  M->>S: 逐阶段求解子目标与动作路径
  S->>M: 返回规划结果
  M->>E: 执行路径前段并更新场景
```

图覆盖 ReKep 的仿真执行。约束目录可预先给定，也可由当前场景和指令生成。

> 核对依据（2026-12-07）：[`huangwl18/ReKep@63c43fdb`](https://github.com/huangwl18/ReKep/tree/63c43fdba60354980258beaeb8a7d48e088e1e3e) 的 [`main.py`](https://github.com/huangwl18/ReKep/blob/63c43fdba60354980258beaeb8a7d48e088e1e3e/main.py)。

## 常见误区

1. 不要把分类标签当作论文结论；标签来自清单维护者的归类。
2. 不要把本页当作方法证明；它只是清单入口。

### 原文核对

附录 A.12 的倒茶仿真对未见位姿和对象分别为 68% 与 72%，对应模仿基线为 31% 与 14%。真机双臂服装评测单列生成策略质量及在正确策略下的执行成功。

十阶段早餐托盘实验需要人工标注关键点及约束，并改为在阶段开头检测。可变形物体实验关闭碰撞检查，优化器在末端任务空间工作。

## 工程实践

分段核对关键点定位、约束脚本和执行结果。换场景时先验证参考对象与约束坐标。

## 局限

遮挡或关键点定位误差会影响约束生成与路径求解，需区分各阶段失败。

## 关联页面

- [Affordance 学习综述](../entities/paper-affordance-learning-embodied-ai-survey.md)
- [Awesome-Affordance-Learning 技术地图](../overview/affordance-awesome-technology-map.md)
- [manipulation.md](../tasks/manipulation.md)、[imitation-learning.md](../methods/imitation-learning.md)

## 参考来源

- [可核查的官方代码归档](../../sources/repos/rekep-robot.md)

- [`sources/papers/affordance_awesome_rekep-spatio-temporal-reasoning-of-relational-keypoint-c.md`](../../sources/papers/affordance_awesome_rekep-spatio-temporal-reasoning-of-relational-keypoint-c.md) — 本条目策展摘录
- [`sources/papers/affordance_awesome_catalog.md`](../../sources/papers/affordance_awesome_catalog.md) — 列表总表
- [`sources/repos/awesome-affordance-learning.md`](../../sources/repos/awesome-affordance-learning.md)
- 论文：<https://arxiv.org/abs/2409.01652>
- [arXiv PDF](https://arxiv.org/pdf/2409.01652)：已通读方法部分（实验与附录以略读为准）：§3.1–3.4 方法

## 推荐继续阅读

- [Awesome-Affordance-Learning 仓库](https://github.com/hq-King/Awesome-Affordance-Learning)
- [原文](https://arxiv.org/abs/2409.01652)

## Awesome Agentic Robots 导航补充

- **论文入口：** [arXiv:2409.01652](https://arxiv.org/abs/2409.01652)。
- **项目或官方发布入口：** [项目页](https://rekep-robot.github.io/)。
- **清单记录：** `survey_ax_2409_01652`；本次仅补充身份与链接，未重新通读或核验已有结论。
