---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2027-01-02
arxiv: "2512.10958"
venue: "arXiv 2025"
summary: "Full-spectrum evaluations of driving world models in the real world."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/sun_awesome_wm_2512_10958_worldlens-full-spectrum-evaluations-of-d.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
original: ../../sources/papers/sun_awesome_wm_2512_10958_worldlens-full-spectrum-evaluations-of-d.md
authors:
  - "Ao Liang"
  - "Lingdong Kong"
  - "Tianyi Yan"
  - "Hongsi Liu"
  - "Wesley Yang"
  - "Ziqi Huang"
  - "Wei Yin"
  - "Jialong Zuo"
  - "Yixuan Hu"
  - "Dekai Zhu"
  - "Dongyue Lu"
  - "Youquan Liu"
  - "Guangfeng Jiang"
  - "Linfeng Li"
  - "Xiangtai Li"
  - "Long Zhuo"
  - "Lai Xing Ng"
  - "Benoit R. Cottereau"
  - "Changxin Gao"
  - "Liang Pan"
  - "Wei Tsang Ooi"
  - "Ziwei Liu"
---

# WorldLens

**WorldLens: Full-Spectrum Evaluations of Driving World Models in Real World** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 497/571** 篇，分组 **82 Autonomous Driving**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2512.10958v2 作者元数据](https://arxiv.org/abs/2512.10958v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

Full-spectrum evaluations of driving world models in the real world.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Full-spectrum evaluations of driving world models in the real world.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    A["待评测的驱动世界模型<br/>生成的驾驶视频"] --> B["WorldLens 五个评测维度 §3"]
    B --> B1["1 Generation（G.1–G.8）<br/>Subject Fidelity / Coherence / Consistency、Depth Discrepancy、Temporal / Semantic / View Consistency、Perceptual Discrepancy"]
    B --> B2["2 Reconstruction（R.1–R.4）<br/>生成视频提升为 Gaussian Field，在原始 / 新视角下重渲染<br/>Photometric Error、Geometric Discrepancy、Novel-View Quality / Discrepancy"]
    B --> B3["3 Action-Following（A.1–A.4）<br/>预训练规划器 UniAD / VAD 在生成式模拟器中<br/>Displacement Error、PDMS、Route Completion、ADS"]
    B --> B4["4 Downstream Task（D.1–D.4）<br/>真实数据预训练的感知模型作用于生成内容<br/>Map Segmentation mIoU、3D 检测 NDS、跟踪 AMOTA、Occupancy RayIoU"]
    B --> B5["5 Human Preference（H.1–H.4）<br/>World Realism / Physical Plausibility / 3D & 4D Consistency / Behavioral Safety"]
    B5 --> C["人工标注 §4.1<br/>10 名标注员分两组独立打分，分歧样本复评<br/>界面同步呈现视频 / 语义掩码 / 深度图 / 3D 框"]
    C --> D["WorldLens-26K §4.2<br/>26,808 条评分记录：分数 + 文字理由"]
    D --> E["WorldLens-Agent §4.3<br/>基于 Qwen3-VL-8B 的 LoRA SFT<br/>输出评分与解释"]
    E --> F["可扩展的自动评测<br/>用于评估新的世界模型"]
```

图依据：基准构建与评测协议流程图，论文 Fig.1–2（五个评测维度）、§3.1–3.5 各维度定义、§4.1–4.3（人工标注、WorldLens-26K、WorldLens-Agent）

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 497/571 |
| 分组 | 82 Autonomous Driving |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2512.10958> |
| 项目页 | <https://worldbench.github.io/worldlens> |

## 核心机制（归纳）

### 策展导读要点

Full-spectrum evaluations of driving world models in the real world.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2512.10958) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **82 Autonomous Driving** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「WorldLens」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **82 Autonomous Driving**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **驾驶世界模型全谱系评测维度**：依据 `arXiv:2512.10958`，WorldLens 将生成画质、3D 几何深/视差一致性与下游闭环感知/规划效用解耦评测，强调跨视角一致性与数据/条件多样性优先于单帧纹理分（清单未绑定源码仓）。

## 源码运行时序图

> 不适用：本条目为基于 `arXiv:2512.10958` 的论文实体节点，清单元数据未绑定可运行官方源码仓库，无源码入口可供绘制运行时序图。

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2512_10958_worldlens-full-spectrum-evaluations-of-d.md`](../../sources/papers/sun_awesome_wm_2512_10958_worldlens-full-spectrum-evaluations-of-d.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2512.10958>
- [arXiv PDF](https://arxiv.org/pdf/2512.10958)：已通读正文：摘要、§1 Introduction、§3 WorldLens（3.1–3.5）、§4 Human Annotation & Evaluation Agent、§5 开头与 Table 1、§6 Conclusion（§2 Related Work、§5 实验分析余下部分与附录未读）

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2512.10958)
