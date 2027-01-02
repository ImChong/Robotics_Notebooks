---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2027-01-02
arxiv: "2603.12655"
venue: "arXiv 2026"
summary: "Bypasses video generation to predict temporal evolution of frozen geometry foundation model features."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/sun_awesome_wm_2603_12655_vggt-world-transforming-vggt-into-an-aut.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
original:
  - ../../sources/papers/sun_awesome_wm_2603_12655_vggt-world-transforming-vggt-into-an-aut.md
authors:
  - "Xiangyu Sun"
  - "Shijie Wang"
  - "Fengyi Zhang"
  - "Lin Liu"
  - "Caiyan Jia"
  - "Ziying Song"
  - "Zi Huang"
  - "Yadan Luo"
---

# VGGT-World

**VGGT-World: Transforming VGGT into an Autoregressive Geometry World Model** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 105/571** 篇，分组 **43 3D & 4D World Models General Purpose**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2603.12655v1 作者元数据](https://arxiv.org/abs/2603.12655v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

Bypasses video generation to predict temporal evolution of frozen geometry foundation model features.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Bypasses video generation to predict temporal evolution of frozen geometry foundation model features.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    V["观测历史帧 k 个视图"] --> ENC["冻结 VGGT 编码器 Φenc（第 0–4 层）<br/>得到几何状态 z1:k"]
    ENC --> CTX["最近 k 个几何状态作为条件 ci"]
    CTX --> FD["双流因果处理器 Fdual<br/>目标块 cross-attend 条件，adaLN 注入流时间 τ"]
    FD --> FS["单流空间去噪器 Fsingle<br/>块内自注意力"]
    FS --> ZP["z-prediction flow matching<br/>直接预测干净目标块 Ẑi"]
    ZP -->|"滑动窗口取最新 k 帧作 ci+1"| CTX
    ZP --> CAT["拼接 z1:k 与预测块 Ẑ1:S"]
    ENC --> CAT
    CAT --> DEC["冻结 Φdec（第 5–47 层）联合传播"]
    DEC --> HEAD["原 VGGT 3D heads"]
    HEAD --> OUT["点云 P1:T 与深度图 D1:T"]
    TR["训练：Stage 1 教师强制 → Stage 2 部分去噪自身 rollout 混合历史<br/>λ 由 0 线性退火到 1"] -.-> FS
```

图依据：论文 §3.1–3.3 / Fig.1

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 105/571 |
| 分组 | 43 3D & 4D World Models General Purpose |
| 出处 | arXiv 2026 |
| 论文 | <https://arxiv.org/abs/2603.12655> |

## 核心机制（归纳）

### 策展导读要点

Bypasses video generation to predict temporal evolution of frozen geometry foundation model features.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2603.12655) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **43 3D & 4D World Models General Purpose** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「VGGT-World」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **43 3D & 4D World Models General Purpose**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 源码运行时序图

**待核对**。已定位 VGGT-World 论文，基础 VGGT 实现不足以核实该版本的时序推理入口。

> 核对依据（2026-12-07）：<https://arxiv.org/abs/2603.12655>。

## 常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

### 原文核对

Cityscapes 深度 short/mid 的对应时距是 187.5/562.5 ms，KITTI 是 200/600 ms。附录估计位姿的 ATE 在 KITTI 和 TartanAir 为 0.4157 m 和 0.1464 m。

所谓 upper bound 是将未来真图送入 VGGT 的上界基线。当前未验证以显式动作条件控制未来，异构大规模数据的长程泛化也未建立。

## 工程实践

固定上下文帧、预测时域及相机条件。比较单帧重建与时序推理时统一所见输入。

## 局限

自回归误差可能随时域累积，短程几何一致性和长期稳定性需要分别测试。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)
- [VGGT 几何状态综述](../overview/vggt-geometric-state-survey.md) — R4 几何世界模型 reuse 地图

## 参考来源

- [`sources/papers/sun_awesome_wm_2603_12655_vggt-world-transforming-vggt-into-an-aut.md`](../../sources/papers/sun_awesome_wm_2603_12655_vggt-world-transforming-vggt-into-an-aut.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2603.12655>
- [arXiv PDF](https://arxiv.org/pdf/2603.12655)：已通读方法部分（实验与附录以略读为准）：§3（Overview、§3.1 几何世界建模、§3.2 块转移、§3.3 Latent Flow Forcing 课程）

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2603.12655)
