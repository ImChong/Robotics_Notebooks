---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2027-01-02
arxiv: "2512.06963"
venue: "arXiv 2025"
summary: "Video generators as generalizable robot manipulators."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/sun_awesome_wm_2512_06963_videovla-video-generators-can-be-general.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
original: ../../sources/papers/sun_awesome_wm_2512_06963_videovla-video-generators-can-be-general.md
authors:
  - "Yichao Shen"
  - "Fangyun Wei"
  - "Zhiying Du"
  - "Yaobo Liang"
  - "Yan Lu"
  - "Jiaolong Yang"
  - "Nanning Zheng"
  - "Baining Guo"
---

# VideoVLA

**VideoVLA: Video Generators Can Be Generalizable Robot Manipulators** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 213/571** 篇，分组 **62 Joint WAM & Unified VLA-World Models**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2512.06963v1 作者元数据](https://arxiv.org/abs/2512.06963v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

Video generators as generalizable robot manipulators.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Video generators as generalizable robot manipulators.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart LR
  T["语言指令 T"] --> TE["T5 文本编码器：226 个 language tokens"]
  O["当前视觉观测 O"] --> VE["CogVideoX 3D-causal VAE 编码器：首帧 latent V1"]
  TE --> DiT
  VE --> DiT
  N["加噪的未来帧 latents + 加噪的 7-D 动作 chunk"] --> DiT
  subgraph DiT["Diffusion Transformer（self-attention 堆叠，DDPM 去噪）"]
    S["拼接序列：T、V1、未来帧 latents、动作 A"]
  end
  DiT --> A["去噪动作 chunk A（K 个 7-D 动作）"]
  DiT --> F["去噪未来帧 latents"]
  F -.->|"可选，仅用于可视化"| VD["视频解码器"]
  A --> X["执行动作，取得新观测并重复"]
  X --> O
```

图依据：论文 §3 Methodology / Fig.2（§3.1 问题设定、§3.3 编码器、§3.4 统一未来建模）

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 213/571 |
| 分组 | 62 Joint WAM & Unified VLA-World Models |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2512.06963> |
| 项目页 | <https://videovla-nips2025.github.io> |

## 核心机制（归纳）

### 策展导读要点

Video generators as generalizable robot manipulators.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2512.06963) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **62 Joint WAM & Unified VLA-World Models** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「VideoVLA」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **62 Joint WAM & Unified VLA-World Models**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **视频生成骨干直接作为联合视觉—动作去噪器**：依据 `arXiv:2512.06963`，VideoVLA 联合去噪未来视频帧序列与机械臂动作块，借助视频生成先验提升跨任务与新物体操作泛化；实机运行需关注多步采样对控制周期的限制（清单未绑定源码仓）。

## 源码运行时序图

> 不适用：本条目为基于 `arXiv:2512.06963` 的论文实体节点，清单元数据未绑定可运行官方源码仓库，无源码入口可供绘制运行时序图。

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2512_06963_videovla-video-generators-can-be-general.md`](../../sources/papers/sun_awesome_wm_2512_06963_videovla-video-generators-can-be-general.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2512.06963>
- [arXiv PDF](https://arxiv.org/pdf/2512.06963)：已通读方法部分（实验与附录以略读为准）：§3.1 Problem Formulation 至 §3.4 Unified Future Modeling

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2512.06963)
