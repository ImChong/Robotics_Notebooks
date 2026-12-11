---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-10-06
arxiv: "2603.28963"
venue: "arXiv 2026"
summary: "Scales multi-agent traffic simulation with self-supervised world models."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
original:
  - ../../sources/papers/sun_awesome_wm_2603_28963_autoworld-scaling-multi-agent-traffic-si.md
sources:
  - ../../sources/papers/sun_awesome_wm_2603_28963_autoworld-scaling-multi-agent-traffic-si.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
---

# AutoWorld

**AutoWorld: Scaling Multi-Agent Traffic Simulation with Self-Supervised World Models** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 399/571** 篇，分组 **82 Autonomous Driving**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Scales multi-agent traffic simulation with self-supervised world models.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Scales multi-agent traffic simulation with self-supervised world models.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    L["无标注 LiDAR 序列 O"] --> V["体素化占据栅格 + VAE 编码<br/>得到潜在占据 Z"]
    V --> W["潜在占据预测世界模型<br/>rectified flow，条件为 Z 历史与 ego 轨迹嵌入"]
    L --> M["相邻帧占据变化 + 自车运动补偿<br/>得到运动图 / 潜在权重图 W"]
    M -->|"加权 flow 损失"| W
    S["初始场景：agent 状态 + 地图 + 红绿灯 + 历史 LiDAR"] --> E["Query-centric Transformer 场景编码 h"]
    S --> W
    W --> Z["预测未来潜在占据 ẑ"]
    Z --> G["时间子采样 + MHCA 池化<br/>全局预测场景上下文 g"]
    Z --> C["逐步条件 c_f = MHCA(h, ẑ ⊕ g)"]
    G --> C
    E --> C
    C --> D["条件扩散去噪网络<br/>生成多 agent 联合未来轨迹"]
    D --> O["N×M 条多样且合理的仿真 rollout"]
    P1["占据级 DPP 引导：采样 N 个未来占据"] -.-> W
    P2["运动级 DPP 引导：每个占据采样 M 条轨迹"] -.-> D
```

图依据：论文 §3.1–3.4 / Fig.2

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 399/571 |
| 分组 | 82 Autonomous Driving |
| 出处 | arXiv 2026 |
| 论文 | <https://arxiv.org/abs/2603.28963> |

## 核心机制（归纳）

### 策展导读要点

Scales multi-agent traffic simulation with self-supervised world models.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2603.28963) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **82 Autonomous Driving** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「AutoWorld」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **82 Autonomous Driving**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **复现边界：** 本页作为策展清单索引节点，未独立公开可运行官方源码入口（见下方核查说明）；若官方后续发布可运行代码仓再补充入口分析。

### 源码运行时序图

**不适用**：已核对 arXiv:2603.28963 全文与清单记录，原文未提供可运行官方开源代码仓库与执行入口。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2603_28963_autoworld-scaling-multi-agent-traffic-si.md`](../../sources/papers/sun_awesome_wm_2603_28963_autoworld-scaling-multi-agent-traffic-si.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2603.28963>
- [arXiv PDF](https://arxiv.org/pdf/2603.28963)：已通读方法部分（实验与附录以略读为准）：§1–3（问题设定、Motion-Aware Latent Occupancy Forecasting、World-Model-Grounded Traffic Simulation、Cascaded Latent Sampling）；§4–5 仅略读

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2603.28963)
