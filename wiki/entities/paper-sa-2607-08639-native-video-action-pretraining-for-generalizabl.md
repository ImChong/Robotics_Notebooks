---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-10-06
arxiv: "2607.08639"
venue: "arXiv 2026"
summary: "Video-action foundation model with semantic visual-action tokenizer, causal pretraining, sparse MoE."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
original:
  - ../../sources/papers/sun_awesome_wm_2607_08639_native-video-action-pretraining-for-gene.md
sources:
  - ../../sources/papers/sun_awesome_wm_2607_08639_native-video-action-pretraining-for-gene.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
---

# Native Video-Action Pretraining for Generalizable Robot Control (LingBot-VA 2.0)

**Native Video-Action Pretraining for Generalizable Robot Control (LingBot-VA 2.0)** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 204/571** 篇，分组 **62 Joint WAM & Unified VLA-World Models**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Video-action foundation model with semantic visual-action tokenizer, causal pretraining, sparse MoE.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Video-action foundation model with semantic visual-action tokenizer, causal pretraining, sparse MoE.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    subgraph S1["阶段一：Semantic Visual-Action Tokenizer（无动作标注视频）"]
        V["输入视频"] --> VE["ViT 视觉 tokenizer 编码器 → 视觉潜变量 z"]
        VE --> VD["解码器重建 L_rec"]
        VF["冻结 Perception Encoder 特征"] -.-> AL["语义对齐 L_align"]
        VE --> AL
        VE --> IDM["Latent Action Tokenizer：IDM 预测潜动作 ℓ_t"]
        IDM --> FDM["FDM 重建下一帧潜变量<br/>前向预测 + 反向一致性 L_ℓ"]
    end
    IDM --> LAT["成对 (视觉潜变量 z, 潜动作 ℓ)：作为第二阶段训练目标"]
    subgraph S2["阶段二：因果 Video-Action 预训练"]
        LAT --> POL["低层 Video-Action 策略<br/>MoT：Video expert（稀疏 MoE DiT）+ Action expert"]
        HR["人类与机器人数据联合训练<br/>共享 world model，分域 action encoder/decoder"] --> POL
        ICL["人类示范视频作为 in-context 视觉任务提示"] --> POL
        MCP["Multi-Chunk Prediction 辅助监督（仅训练时）"] --> POL
    end
    subgraph S3["推理：分层规划 + Foresight Reasoning"]
        PL["高层 VLM Planner（约 2 Hz）<br/>输出 done / instruction / generation_instruction / local_scene_description"] --> BUF["异步共享 buffer"]
        BUF -- "每个 action chunk 边界读取最新 subtask 上下文" --> RUN["策略预测下一 action chunk"]
        RUN --> EXE["机器人执行当前 chunk"]
        EXE --> OBS["真实观测编码为 z_t+1"]
        OBS -- "覆盖 KV cache 中预测的 latent，重新 grounding" --> RUN
    end
    POL --> RUN
```

图依据：论文 §2.2（Fig.2）、§2.3.1（Fig.3）、§2.3.2–2.3.7（Fig.5–6）。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 204/571 |
| 分组 | 62 Joint WAM & Unified VLA-World Models |
| 出处 | arXiv 2026 |
| 论文 | <https://arxiv.org/abs/2607.08639> |

## 核心机制（归纳）

### 策展导读要点

Video-action foundation model with semantic visual-action tokenizer, causal pretraining, sparse MoE.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2607.08639) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **62 Joint WAM & Unified VLA-World Models** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Native Video-Action Pretraining for Generalizable Robot Control (LingBot-VA 2.0)」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **62 Joint WAM & Unified VLA-World Models**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **复现边界：** 本页作为策展清单索引节点，未独立公开可运行官方源码入口（见下方核查说明）；若官方后续发布可运行代码仓再补充入口分析。

### 源码运行时序图

**不适用**：已核对 arXiv:2607.08639 全文与清单记录，原文未提供可运行官方开源代码仓库与执行入口。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2607_08639_native-video-action-pretraining-for-gene.md`](../../sources/papers/sun_awesome_wm_2607_08639_native-video-action-pretraining-for-gene.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2607.08639>
- [arXiv PDF](https://arxiv.org/pdf/2607.08639)：已通读方法部分（实验与附录以略读为准）：摘要、§2.1–2.3.7（Preliminary、Semantic Visual-Action Tokenizer、分层规划、MoE、MCP、ICL、人机联合训练、训练配方、Foresight Reasoning）、Fig.2–6

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2607.08639)
