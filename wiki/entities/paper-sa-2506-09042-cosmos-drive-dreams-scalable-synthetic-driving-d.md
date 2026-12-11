---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-10-06
arxiv: "2506.09042"
venue: "arXiv 2025"
summary: "Scalable synthetic driving data generation with world foundation models."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
original:
  - ../../sources/papers/sun_awesome_wm_2506_09042_cosmos-drive-dreams-scalable-synthetic-d.md
sources:
  - ../../sources/papers/sun_awesome_wm_2506_09042_cosmos-drive-dreams-scalable-synthetic-d.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
---

# Cosmos-Drive-Dreams

**Cosmos-Drive-Dreams: Scalable Synthetic Driving Data Generation with World Foundation Models** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 406/571** 篇，分组 **82 Autonomous Driving**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Scalable synthetic driving data generation with world foundation models.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Scalable synthetic driving data generation with world foundation models.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    subgraph S1["步骤 1：渲染控制输入"]
        L["结构化标注：HDMap、3D cuboid、轨迹<br/>（RDS-HQ / Waymo Open）"] --> HM["按自车相机内外参渲染像素对齐的 HDMap 视频"]
        W["网络真实驾驶视频（单目 RGB）"] --> AN["Cosmos-7B-Annotate-Sample-AV：<br/>标注出 HDMap 与 LiDAR 深度"] --> HM
    end
    subgraph S2["步骤 2：单视角视频合成"]
        CAP["原始视频描述 caption"] --> PR["提示词改写器 Qwen2.5-7B-Instruct：<br/>只改天气/时段（晴、雨、雪、雾、清晨、黄金时段、夜晚）"]
        HM --> CT["Cosmos-Transfer1-7B-Sample-AV：<br/>冻结基座 + HDMap/LiDAR ControlNet 分支"]
        PR --> CT
    end
    subgraph S3["步骤 3：多视角扩展"]
        CT --> MV["Cosmos-7B-Single2Multiview-Sample-AV：<br/>前视干净 token 为条件，生成其余视角（逐视角文本交叉注意力）"]
    end
    subgraph S4["步骤 4：拒绝采样"]
        MV --> VLM["VLM 过滤 Qwen2.5-VL-7B-Instruct：<br/>判定 Clean / Artifacted，丢弃有伪影样本"]
    end
    VLM --> SDG["合成数据 + 原始标注（cuboid、地图、轨迹）<br/>→ 下游 3D 车道线检测 / 3D 目标检测 / 驾驶策略学习"]
    BASE["Cosmos-1 基座 Cosmos-7B-Text2World → 在 RDS 驾驶数据上后训练"] -.-> CT
    BASE -.-> MV
```

图依据：论文 §2（Cosmos-Drive 模型套件，Fig.2–4、6–7）、§3.1–3.3（流水线 Step ➊–➍）；§4 为下游评测。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 406/571 |
| 分组 | 82 Autonomous Driving |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2506.09042> |
| 项目页 | <https://research.nvidia.com/labs/toronto-ai/cosmos_drive_dreams> |

## 核心机制（归纳）

### 策展导读要点

Scalable synthetic driving data generation with world foundation models.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2506.09042) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **82 Autonomous Driving** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Cosmos-Drive-Dreams」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **82 Autonomous Driving**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **复现边界：** 本页作为策展清单索引节点，未独立公开可运行官方源码入口（见下方核查说明）；若官方后续发布可运行代码仓再补充入口分析。

### 源码运行时序图

**不适用**：已核对 arXiv:2506.09042 全文与清单记录，原文未提供可运行官方开源代码仓库与执行入口。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2506_09042_cosmos-drive-dreams-scalable-synthetic-d.md`](../../sources/papers/sun_awesome_wm_2506_09042_cosmos-drive-dreams-scalable-synthetic-d.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2506.09042>
- [arXiv PDF](https://arxiv.org/pdf/2506.09042)：已通读方法部分（实验与附录以略读为准）：§2.1–2.5 模型套件（§2.6 LiDAR 生成略读）、§3.1–3.3 流水线

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2506.09042)
