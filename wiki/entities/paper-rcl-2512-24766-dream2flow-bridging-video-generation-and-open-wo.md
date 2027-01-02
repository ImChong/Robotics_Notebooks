---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2512.24766"
venue: "arXiv preprint"
summary: "Dream2Flow converts generated human-interaction videos into 3D object trajectories, then uses domain-specific optimization or reinforcement learning to make a robot realize them. Its central benefit is an object-level in"
related:
  - paper-rcl-wam-robot-learning-control-survey.md
  - ../overview/rcl-awesome-wam-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2512_24766_dream2flow-bridging-video-generation-and.md
  - ../../sources/papers/rcl_awesome_wam_catalog.md
  - ../../sources/repos/awesome-world-action-models-rcl.md
original: ../../sources/papers/rcl_awesome_wam_2512_24766_dream2flow-bridging-video-generation-and.md
authors:
  - "Karthik Dharmarajan"
  - "Wenlong Huang"
  - "Jiajun Wu"
  - "Li Fei-Fei"
  - "Ruohan Zhang"
institutions: [stanford]
---

# Dream2Flow

**Dream2Flow: Bridging Video Generation and Open-World Manipulation with 3D Object Flow** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 311/564** 篇，分组 **WAMs**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2512.24766v1 作者元数据](https://arxiv.org/abs/2512.24766v1)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2512.24766v1) 中明确匹配的已注册机构：Stanford University。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

Dream2Flow converts generated human-interaction videos into 3D object trajectories, then uses domain-specific optimization or reinforcement learning to make a robot realize them. Its central benefit is an object-level interface across embodiments; its reliability still depends on video geometry, tracking, contact as...

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- Dream2Flow converts generated human-interaction videos into 3D object trajectories, then uses domain-specific optimization or reinforcement learning to make a robot realize them. Its central benefit is an object-level interface across embodiments; its reliability still depends on video geometry, tracking, contact as...
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    I["任务指令 ℓ + 初始 RGB-D 观测<br/>（工作区图像不含机器人）"] --> V["图像到视频生成模型<br/>生成任务视频 V_t"]
    V --> DEP["SpatialTrackerV2 视频深度<br/>首帧对齐机器人深度 D_0 标定尺度"]
    I --> GD["Grounding DINO 框 → SAM 2 掩码"]
    GD --> TR["CoTracker3 2D 点追踪<br/>得到轨迹与可见性"]
    V --> TR
    TR --> LIFT["结合深度与相机内外参提升到 3D"]
    DEP --> LIFT
    LIFT --> FLOW["3D 物体流 P_1:T"]
    FLOW --> ACT["动作推断：最小化物体流跟踪代价 λ_task + 控制代价 λ_control"]
    ACT --> D1["仿真 Push-T：学习动力学模型 + random shooting"]
    ACT --> D2["真实世界：AnyGrasp 候选 + HaMeR 选抓取<br/>刚性抓取模型 + PyRoki 轨迹优化"]
    ACT --> D3["仿真开门：以物体流为奖励的 SAC 强化学习"]
    D1 --> R["机器人执行动作"]
    D2 --> R
    D3 --> R
```

图依据：论文 §III-A 问题形式化、§III-B 3D 物体流提取、§III-C 动作推断、Fig. 2。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 311/564 |
| 分组 | WAMs |
| 出处 | arXiv preprint |
| 论文 | <https://arxiv.org/abs/2512.24766> |
| 子类 / 象限 | 视觉规划与IDM · 三维多视角建模 · 四象限外 |

## 核心机制（归纳）

### 策展导读要点

Dream2Flow converts generated human-interaction videos into 3D object trajectories, then uses domain-specific optimization or reinforcement learning to make a robot realize them. Its central benefit is an object-level interface across embodiments; its reliability still depends on video geometry, tracking, contact as...

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2512.24766) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **WAMs** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Dream2Flow」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **WAMs**，以及 Contribution 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **3D 物体流桥接：** 利用生成式视频模型的 3D object flow 驱动开放世界操作时，须参照 `arXiv:2512.24766` 核对光流/点跟踪精度与物理接触抓握约束。

## 源码运行时序图

不适用：本页为 RCL Awesome World-Action Models 清单论文索引节点（清单未绑定官方实现仓库）；方法细节以 `arXiv:2512.24766` 原文为准。

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Contribution 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World-Action Models（RCL）](paper-rcl-wam-robot-learning-control-survey.md)
- 技术地图：[RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/rcl_awesome_wam_2512_24766_dream2flow-bridging-video-generation-and.md`](../../sources/papers/rcl_awesome_wam_2512_24766_dream2flow-bridging-video-generation-and.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2512.24766>
- [arXiv PDF](https://arxiv.org/pdf/2512.24766)：已通读方法部分（实验与附录以略读为准）：摘要、§III 方法（§III-A/B/C）

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2512.24766)
