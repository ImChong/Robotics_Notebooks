---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2027-01-02
arxiv: "2607.17521"
venue: "arXiv 2026"
summary: "Geometry world action model for autonomous driving."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/sun_awesome_wm_2607_17521_geoworldad-geometry-world-action-model-f.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
original: ../../sources/papers/sun_awesome_wm_2607_17521_geoworldad-geometry-world-action-model-f.md
authors:
  - "Songyan Zhang"
  - "Jinyuan Tian"
  - "Hanbing Li"
  - "Daqi Liu"
  - "Hao Chen"
  - "Wenhui Huang"
  - "Fang Li"
  - "Guang Chen"
  - "Hangjun Ye"
  - "Long Chen"
  - "Kuiyuan Yang"
  - "Chen Lv"
---

# GeoWorldAD

**GeoWorldAD: Geometry World Action Model for Autonomous Driving** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 440/571** 篇，分组 **82 Autonomous Driving**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2607.17521v2 作者元数据](https://arxiv.org/abs/2607.17521v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

Geometry world action model for autonomous driving.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Geometry world action model for autonomous driving.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
  VID["输入视频序列 (T 帧)"] --> ENC["DINOv2 视觉编码器<br/>图像 patch token"]
  subgraph VG["视频几何模型 EgoStreamVGGT（基于 StreamVGGT）"]
    ENC --> DEC["24 块 Transformer 解码器<br/>frame-attention + global-attention"]
    DEC --> MS["取第 4 / 11 / 17 / 23 层<br/>多尺度几何 token G"]
    MS --> DPT["DPT 头 + 相机 token<br/>点图 / 深度 / 相机位姿（4D 重建，训练监督）"]
  end
  EGO["自车状态<br/>速度 / 转向 / 高层指令 → MLP 嵌入"] --> GWM
  subgraph GW["几何世界模型"]
    GWM["Q-Former 式聚合<br/>可学习未来 token 交叉注意各层几何 token<br/>再做因果未来自注意力（4 阶段）"] --> QF["潜在未来几何 token Q_fut"]
    QF --> FD["预测未来深度（训练监督，2 秒 / 4 个 chunk）"]
  end
  MS --> GWM
  subgraph AM["几何导向动作模型"]
    TQ["可学习轨迹 queries<br/>64 个提案"] --> P4["4 阶段现在几何聚合<br/>逐尺度交叉注意 G 与自车嵌入"]
    P4 --> PF["1 阶段未来几何精炼<br/>交叉注意 Q_fut"]
    PF --> TRJ["轨迹提案 (x, y, θ)"]
    PF --> SC["提案评分头"]
  end
  MS --> P4
  EGO --> P4
  QF --> PF
  TRJ --> OUT["规划轨迹"]
  SC --> OUT
```

图依据：论文 §3.1–§3.3 / Fig.2。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 440/571 |
| 分组 | 82 Autonomous Driving |
| 出处 | arXiv 2026 |
| 论文 | <https://arxiv.org/abs/2607.17521> |

## 核心机制（归纳）

### 策展导读要点

Geometry world action model for autonomous driving.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2607.17521) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **82 Autonomous Driving** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「GeoWorldAD」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **82 Autonomous Driving**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 工程实践

- 依据 [arXiv:2607.17521](https://arxiv.org/abs/2607.17521) 核对的方法与实验设置进行设计对比；复现前需重点核实输入观测分辨率、控制频率、训练数据配比与真机硬件接口约束。

## 源码运行时序图

**不适用**（经核对 arXiv:2607.17521 PDF 全文与相关归档，截至目前论文未发布可运行的官方开源代码/训练推理脚本或仓库仅含占位 README；工程复现需依据论文方法节自建或等待官方发布）。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2607_17521_geoworldad-geometry-world-action-model-f.md`](../../sources/papers/sun_awesome_wm_2607_17521_geoworldad-geometry-world-action-model-f.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2607.17521>
- [arXiv PDF](https://arxiv.org/pdf/2607.17521)：已通读方法部分（实验与附录以略读为准）：§1 Introduction、§3.1 视频几何模型、§3.2 几何世界模型、§3.3 几何世界动作模型、§4.1 数据集与指标

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2607.17521)
