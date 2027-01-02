---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2027-01-02
arxiv: "2510.26583"
venue: "arXiv 2025"
summary: "Native multimodal models are world learners."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/sun_awesome_wm_2510_26583_emu3-5-native-multimodal-models-are-worl.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
original: ../../sources/papers/sun_awesome_wm_2510_26583_emu3-5-native-multimodal-models-are-worl.md
authors:
  - "Yufeng Cui"
  - "Honghao Chen"
  - "Haoge Deng"
  - "Xu Huang"
  - "Xinghang Li"
  - "Jirong Liu"
  - "Yang Liu"
  - "Zhuoyan Luo"
  - "Jinsheng Wang"
  - "Wenxuan Wang"
  - "Yueze Wang"
  - "Chengyuan Wang"
  - "Fan Zhang"
  - "Yingli Zhao"
  - "Ting Pan"
  - "Xianduo Li"
  - "Zecheng Hao"
  - "Wenxuan Ma"
  - "Zhuo Chen"
  - "Yulong Ao"
  - "Tiejun Huang"
  - "Zhongyuan Wang"
  - "Xinlong Wang"
---

# Emu3.5

**Emu3.5: Native Multimodal Models are World Learners** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 146/571** 篇，分组 **47 General Foundation World Models**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2510.26583v1 作者元数据](https://arxiv.org/abs/2510.26583v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

Native multimodal models are world learners.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Native multimodal models are world learners.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    D["视频交错数据（连续帧 + 转录文本）、图文对、any-to-image、纯文本数据"] --> TK["统一离散化：文本沿用 Qwen tokenizer，图像用 IBQ 视觉 tokenizer 转为视觉 token"]
    TK --> P1["预训练（两阶段，约 13T token）：decoder-only Transformer，统一 next-token prediction"]
    P1 --> SFT["监督微调 SFT：建立统一多模态生成接口"]
    SFT --> RL["强化学习：多任务奖励系统 + GRPO"]
    RL --> DIDA["DiDA 离散扩散适配：用自蒸馏数据，图像 token 由顺序解码改为并行生成"]
    DIDA --> INF["混合推理：文本顺序生成 + 图像并行生成；FSM 调度器管理文本/图像阶段切换"]
    INF --> DEC["图像解码器（可选扩散解码器）/ 关键帧 token 条件下的扩散视频解码器"]
    DEC --> OUT["交错的图文（含视频关键帧）输出"]
```

图依据：论文 Fig. 3（架构）、Fig. 4（训练流程）、Fig. 9–10，及 §2 Model Architecture、§4.3 DiDA 与推理框架。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 146/571 |
| 分组 | 47 General Foundation World Models |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2510.26583> |
| 项目页 | <https://emu.world/pages/web/landingPage> |

## 核心机制（归纳）

### 策展导读要点

Native multimodal models are world learners.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2510.26583) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **47 General Foundation World Models** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Emu3.5」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **47 General Foundation World Models**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **原生多模态下一状态统一预测与 DiDA 解码**：依据 `arXiv:2510.26583`，Emu3.5 在统一自回归框架中融合视觉—语言推理与多模态世界状态预测并辅以离散扩散加速（DiDA），落地长上下文交互推理需关注 KV cache 与图像词元码率预算（清单未绑定源码仓）。

## 源码运行时序图

> 不适用：本条目为基于 `arXiv:2510.26583` 的论文实体节点，清单元数据未绑定可运行官方源码仓库，无源码入口可供绘制运行时序图。

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2510_26583_emu3-5-native-multimodal-models-are-worl.md`](../../sources/papers/sun_awesome_wm_2510_26583_emu3-5-native-multimodal-models-are-worl.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2510.26583>
- [arXiv PDF](https://arxiv.org/pdf/2510.26583)：已通读方法部分（实验与附录以略读为准）：§2 Model Architecture（Fig. 3–4、tokenizer 与解码器）、预训练数据概述、§4.3 DiDA 与推理基础设施（Fig. 9–10）

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2510.26583)
