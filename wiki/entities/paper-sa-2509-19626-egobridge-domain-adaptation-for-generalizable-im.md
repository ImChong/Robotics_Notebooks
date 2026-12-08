---
type: entity
tags:
- paper
- awesome-egocentric-vision
- sun254667-ego
- awesome-world-action-models-rcl
- rcl-wam-catalog
status: complete
updated: 2026-12-07
arxiv: '2509.19626'
venue: NeurIPS 2025
summary: Optimal transport alignment between human visual-action distributions, improving imitation success rate by 44% over standard baselines
related:
- ../entities/awesome-egocentric-vision.md
- ../overview/sun-awesome-ego-technology-map.md
- ../methods/vla.md
- ../methods/imitation-learning.md
- ../tasks/manipulation.md
- ../tasks/teleoperation.md
- paper-rcl-wam-robot-learning-control-survey.md
- ../overview/rcl-awesome-wam-technology-map.md
- ../methods/generative-world-models.md
- ../tasks/locomotion.md
sources:
  - ../../sources/papers/sun_awesome_ego_2509_19626_egobridge-domain-adaptation-for-generali.md
  - ../../sources/papers/sun_awesome_ego_catalog.md
  - ../../sources/repos/awesome-egocentric-vision.md
  - ../../sources/papers/rcl_awesome_wam_ref_646db90b75f1827a347d_egobridge-domain-adaptation-for-generali.md
  - ../../sources/papers/rcl_awesome_wam_catalog.md
  - ../../sources/repos/awesome-world-action-models-rcl.md
project_id: sa-2509-19626-egobridge-domain-adaptation-for-generalizable-im
original:
  - ../../sources/papers/sun_awesome_ego_2509_19626_egobridge-domain-adaptation-for-generali.md
---

# EgoBridge

**EgoBridge: Domain Adaptation for Generalizable Imitation from Egocentric Human Videos** 收录于 [Awesome Egocentric Vision](https://github.com/sun254667/awesome-egocentric-vision) **第 078/249** 篇，分组 **27 Embodied AI & Vision-Language-Action Ego-VLA**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Optimal transport alignment between human visual-action distributions, improving imitation success rate by 44% over standard baselines

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Ego | Egocentric Vision | 第一人称可穿戴视角感知 |
| HOI | Hand–Object Interaction | 手–物交互理解 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| VLM | Vision-Language Model | 视觉–语言模型 |

| WAM | World Action Model | 世界预测与动作生成耦合 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- Optimal transport alignment between human visual-action distributions, improving imitation success rate by 44% over standard baselines
- 想横向对照同一分组的其他工作，可以从 [Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 078/249 |
| 分组 | 27 Embodied AI & Vision-Language-Action Ego-VLA |
| 出处 | NeurIPS 2025 |
| 论文 | <https://arxiv.org/abs/2509.19626> |

## 核心机制（归纳）

### 策展导读要点

Optimal transport alignment between human visual-action distributions, improving imitation success rate by 44% over standard baselines

> 注：以下机制基于通读 [arXiv:2509.19626 HTML 原文](https://arxiv.org/abs/2509.19626)（§4 EgoBridge）核对补充：面向 Project Aria 采集的第一人称人类示范与同配型遥操作机器人数据，共享观测编码器分别提取隐特征，先通过动态时间规整（DTW）缓解人机速度/运动学时序错位以度量行为轨迹相似度，再以可微 Sinkhorn 最优传输（OT）对齐联合分布（隐特征, 动作），并与端到端行为克隆损失协同训练策略解码器。

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

### 方法流程图（基于 arXiv:2509.19626 §4）

```mermaid
flowchart LR
  HUM["Project Aria 第一人称人类数据 (观测, 手部动作轨迹)"] --> ENC["共享观测编码器与手-眼坐标系表征"]
  ROB["遥操作机器人数据 (观测, SE(3) 动作轨迹)"] --> ENC
  ENC --> DTW["DTW 度量跨本体动作轨迹相似度 (对齐速度/时序差异)"]
  DTW --> OT["可微 Sinkhorn 最优传输 L_OT (对齐联合隐特征-动作分布)"]
  OT --> POL["共享多块 Transformer 策略解码器 (L_BC + L_OT 协同训练)"]
```

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2509.19626) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 的 **27 Embodied AI & Vision-Language-Action Ego-VLA** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「EgoBridge」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **27 Embodied AI & Vision-Language-Action Ego-VLA**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 源码运行时序图

**待核对**。已核对 EgoBridge 原文与项目入口，未确认发布版域适配训练代码。

> 核对依据（2026-12-07）：<https://ego-bridge.github.io/>、<https://arxiv.org/abs/2509.19626>。

## 常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

### 原文核对

按 Table 2，抽屉域内 MSE 伪配对 14%，DTW 联合 OT 为 47%；未见行为为 17% 与 33%。PushT 在背景变化并镜像时 EgoBridge 39%，普通 OT 8%。

正文把抽屉域内替代值写成 17%，与表冲突。真机两域动作块都含 100 点，但人约 0.9 秒、机器人 2 秒，不能按等时长逐帧配对。

## 工程实践

分别评估观测与动作侧的对齐效果，保留最优传输代价及时间配对规则。

## 局限

特征空间与行为覆盖影响输运匹配；人机可达性差异较大时应检查候选动作是否可执行。

## 关联页面

- 列表实体：[Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md)
- 技术地图：[Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md)
- 方法/任务：[vla.md](../methods/vla.md)、[manipulation.md](../tasks/manipulation.md)

- 列表实体：[Awesome World-Action Models（RCL）](paper-rcl-wam-robot-learning-control-survey.md)
- 技术地图：[RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

- [imitation-learning](../methods/imitation-learning.md)
- [teleoperation](../tasks/teleoperation.md)
- [awesome-world-action-models-rcl](paper-rcl-wam-robot-learning-control-survey.md)
- [locomotion](../tasks/locomotion.md)

## 参考来源

- [`sources/papers/sun_awesome_ego_2509_19626_egobridge-domain-adaptation-for-generali.md`](../../sources/papers/sun_awesome_ego_2509_19626_egobridge-domain-adaptation-for-generali.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_ego_catalog.md`](../../sources/papers/sun_awesome_ego_catalog.md) — 列表总表
- [`sources/repos/awesome-egocentric-vision.md`](../../sources/repos/awesome-egocentric-vision.md)
- 论文：<https://arxiv.org/abs/2509.19626>

- [`sources/papers/rcl_awesome_wam_ref_646db90b75f1827a347d_egobridge-domain-adaptation-for-generali.md`](../../sources/papers/rcl_awesome_wam_ref_646db90b75f1827a347d_egobridge-domain-adaptation-for-generali.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://neurips.cc/virtual/2025/poster/119049>

## 推荐继续阅读

- [Awesome Egocentric Vision 仓库](https://github.com/sun254667/awesome-egocentric-vision)
- [原文](https://arxiv.org/abs/2509.19626)

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://neurips.cc/virtual/2025/poster/119049)
