---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2605.12090"
code: https://github.com/OpenMOSS/Awesome-WAM
summary: "Vision-Language-Action (VLA) models have achieved strong semantic generalization for embodied policy learning, yet they learn reactive observation-to-action mappings without explicitly modeling how the physical world evo"
related:
  - paper-rcl-wam-robot-learning-control-survey.md
  - ../overview/rcl-awesome-wam-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2605_12090_world-action-models-the-next-frontier-in.md
  - ../../sources/papers/rcl_awesome_wam_catalog.md
  - ../../sources/repos/awesome-world-action-models-rcl.md
original: ../../sources/papers/rcl_awesome_wam_2605_12090_world-action-models-the-next-frontier-in.md
authors:
  - "Siyin Wang"
  - "Junhao Shi"
  - "Zhaoyang Fu"
  - "Xinzhe He"
  - "Feihong Liu"
  - "Chenchen Yang"
  - "Yikang Zhou"
  - "Zhaoye Fei"
  - "Jingjing Gong"
  - "Jinlan Fu"
  - "Mike Zheng Shou"
  - "Xuanjing Huang"
  - "Xipeng Qiu"
  - "Yu-Gang Jiang"
---

# World Action Models: The Next Frontier in Embodied AI（arXiv:2605.12090）

**World Action Models: The Next Frontier in Embodied AI** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 221/564** 篇，分组 **Related resources**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2605.12090v1 作者元数据](https://arxiv.org/abs/2605.12090v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

Vision-Language-Action (VLA) models have achieved strong semantic generalization for embodied policy learning, yet they learn reactive observation-to-action mappings without explicitly modeling how the physical world evolves under intervention. A growing body of work addresses this limitation by integrating world mo...

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- Vision-Language-Action (VLA) models have achieved strong semantic generalization for embodied policy learning, yet they learn reactive observation-to-action mappings without explicitly modeling how the physical world evolves under intervention. A growing body of work addresses this limitation by integrating world mo...
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
  R["World Action Models (WAMs) 综述<br/>Fig. 2 Roadmap to WAM"]
  R --> S2["Sec. 2 Definitions and Formalism<br/>WAM 的两条判据 + 与 VAM / Video Policy / AWM 的区分"]
  R --> BG["Background（Sec. 3）"]
  BG --> BG1["VLAs"]
  BG --> BG2["World Model：Action-Conditioned · Language-Conditioned · Embodied World Model"]
  BG --> BG3["WM for VLA：Imitation Learning · Reinforcement Learning · Evaluation"]
  R --> AR["Architecture（Sec. 4）"]
  AR --> C["Cascaded WAM"]
  C --> C1["Explicit（像素空间显式规划）"]
  C --> C2["Implicit（潜空间隐式规划）"]
  AR --> J["Joint WAM"]
  J --> J1["Autoregression"]
  J --> J2["Diffusion-based"]
  R --> TD["Training data（Sec. 5）"]
  TD --> TD1["Robot-centric Teleoperation"]
  TD --> TD2["UMI-style Human Demonstration"]
  TD --> TD3["Simulation Data"]
  TD --> TD4["Human Data（人类 / 第一人称数据）"]
  R --> EV["Evaluation（Sec. 6）"]
  EV --> EV1["World Model：Visual Fidelity · Physical Commonsense · Action Plausibility"]
  EV --> EV2["Action Policy：General · Bimanual and Humanoid Form<br/>Mobile Manipulation · Contact and Deformation Manipulation · Real-Device"]
  R --> OC["Sec. 7 Open challenges and Opportunities"]
```

图依据：综述分类体系图，依据论文 §1 末的全文组织列表、Fig. 2（The comprehensive roadmap and taxonomy of WAMs）与 §4 开头对 Cascaded / Joint 的划分。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 221/564 |
| 分组 | Related resources |
| 出处 | 见清单 / 原文 |
| 论文 | <https://arxiv.org/abs/2605.12090> |
| 代码/项目 | <https://github.com/OpenMOSS/Awesome-WAM> |
| 子类 / 象限 | 综述与技术资源 · 不适用 |

## 核心机制（归纳）

### 策展导读要点

Vision-Language-Action (VLA) models have achieved strong semantic generalization for embodied policy learning, yet they learn reactive observation-to-action mappings without explicitly modeling how the physical world evolves under intervention. A growing body of work addresses this limitation by integrating world mo...

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2605.12090) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **Related resources** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「World Action Models」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Related resources**，以及 Contribution 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **系统性分类与榜单索引（`OpenMOSS/Awesome-WAM @ aa6cd05`）**：综述将世界-动作模型划分为级联与联合（Cascaded / Joint WAMs）两类，配套仓库维护交互式文献清单与评测对比前端（`index.html`、`leaderboard/`、`script.js`）。

## 源码运行时序图

不适用：本页对应的论文（`arXiv:2605.12090`）为世界-动作模型领域系统综述，`OpenMOSS/Awesome-WAM @ aa6cd05` 为论文文献目录及静态排行榜前端源码，不含可运行的策略训练或控制源码。

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Contribution 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World-Action Models（RCL）](paper-rcl-wam-robot-learning-control-survey.md)
- 技术地图：[RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/rcl_awesome_wam_2605_12090_world-action-models-the-next-frontier-in.md`](../../sources/papers/rcl_awesome_wam_2605_12090_world-action-models-the-next-frontier-in.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2605.12090>
- [arXiv PDF](https://arxiv.org/pdf/2605.12090)：已读与流程图相关的章节（其余部分以略读为准）：摘要、§1、§2（定义与区分）、§3 / §4 / §5 / §6 / §7 的章节标题与开头段落、Fig. 2；各小节的具体方法综述与表格略读

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2605.12090)
