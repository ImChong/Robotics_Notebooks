---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2027-01-02
arxiv: "2507.12898"
venue: "arXiv 2025"
summary: "Embodied video diffusion model for generalist manipulation."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/sun_awesome_wm_2507_12898_vidar-embodied-video-diffusion-model-for.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
original: ../../sources/papers/sun_awesome_wm_2507_12898_vidar-embodied-video-diffusion-model-for.md
authors:
  - "Yao Feng"
  - "Hengkai Tan"
  - "Xinyi Mao"
  - "Chendong Xiang"
  - "Guodong Liu"
  - "Shuhe Huang"
  - "Hang Su"
  - "Jun Zhu"
---

# Vidar: Embodied Video Diffusion Manipulation（arXiv:2507.12898）

**Vidar: Embodied Video Diffusion Model for Generalist Manipulation** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 338/571** 篇，分组 **812 Manipulation**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2507.12898v4 作者元数据](https://arxiv.org/abs/2507.12898v4)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

Embodied video diffusion model for generalist manipulation.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Embodied video diffusion model for generalist manipulation.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    D["预训练数据：约 750K 多视角双臂机器人 episode<br/>（Agibot / RDT / Robomind / Franka 等）"] --> U["统一观测空间 Unified Observation Space<br/>多视角图像拼接 + 机器人/相机/任务指令"]
    U --> P["Stage 1 预训练：Embodied Video Foundation Model<br/>（rectified flow，仅学视频、不含动作）"]
    P --> F["Stage 2 微调：目标平台 Aloha<br/>约 20 分钟人类示范，全参数 SFT"]
    I["输入：当前观测 + 语言指令"] --> G["视频生成：K 个随机种子的候选视频"]
    F --> G
    G --> T["Test-time Scaling<br/>评估器 CLIP/VLM 打分，选最优视频"]
    T --> M["Masked Inverse Dynamics Model (MIDM)<br/>mask 预测网络 U + 动作回归网络 R"]
    M --> A["机器人动作 Action"]
```

图依据：论文 §2.1–2.3 / Fig.1（Agibot/RDT/Robomind/Franka 来自 Fig.1 标注）

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 338/571 |
| 分组 | 812 Manipulation |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2507.12898> |

## 核心机制（归纳）

### 策展导读要点

Embodied video diffusion model for generalist manipulation.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2507.12898) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **812 Manipulation** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Vidar」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **812 Manipulation**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **跨双臂具身视频扩散微调与任意视角逆动力学对齐**：依据 `arXiv:2507.12898`，Vidar 将多视角观测统一至 Embodied Video 空间并结合掩码逆动力学（MIDM）恢复不同双臂构型控制指令，实作须严格隔离训练期与部署期相机视角分布偏移（清单未绑定源码仓）。

## 源码运行时序图

> 不适用：本条目为基于 `arXiv:2507.12898` 的论文实体节点，清单元数据未绑定可运行官方源码仓库，无源码入口可供绘制运行时序图。

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2507_12898_vidar-embodied-video-diffusion-model-for.md`](../../sources/papers/sun_awesome_wm_2507_12898_vidar-embodied-video-diffusion-model-for.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2507.12898>
- [arXiv PDF](https://arxiv.org/pdf/2507.12898)：已通读方法部分（实验与附录以略读为准）：§1 引言、§2 方法（2.1 问题形式化、2.2 视频生成模型、2.3 MIDM）、Fig.1

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2507.12898)
