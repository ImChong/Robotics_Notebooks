---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-10-06
arxiv: "2606.11187"
venue: "arXiv 2026"
summary: "Multi-chunk prediction framework enabling faster training, higher accuracy, and accelerated inference."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/sun_awesome_wm_2606_11187_next-forcing-causal-world-modeling-with.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
original: ../../sources/papers/sun_awesome_wm_2606_11187_next-forcing-causal-world-modeling-with.md
---

# Next Forcing

**Next Forcing: Causal World Modeling with Multi-Chunk Prediction** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 083/571** 篇，分组 **42 Visual / Video World Models**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Multi-chunk prediction framework enabling faster training, higher accuracy, and accelerated inference.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Multi-chunk prediction framework enabling faster training, higher accuracy, and accelerated inference.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    CTX["干净历史 chunk（teacher forcing）+ 语言指令 ℓ"] --> MAIN
    CUR["加噪的当前 chunk"] --> MAIN["主模型：30 层 Transformer（MoT：视频流 + 动作流，跨模态注意力）"]
    MAIN --> LV["视频 flow-matching 损失 L_video（当前 chunk）"]
    MAIN --> ACT["动作流经逆动力学解码动作 → L_action"]
    MAIN --> FU["多层特征融合：取第 4/12/20/30 层隐状态拼接，两层 MLP → h_fuse"]
    FU --> M1["MCP 模块 1：预测 next1 chunk（3 个 Transformer block）"]
    N1["加噪的 next1 目标（独立噪声，更大的 timestep shift）"] --> M1
    M1 --> M2["MCP 模块 2：预测 next2 chunk"]
    N2["加噪的 next2 目标"] --> M2
    M2 --> M3["MCP 模块 3：预测 next3 chunk"]
    N3["加噪的 next3 目标"] --> M3
    M1 --> LM["MCP 损失 L_MCP[k]，梯度经 h_fuse 回传主模型"]
    M2 --> LM
    M3 --> LM
    LV --> TOT["总损失 = L_video + L_action + Σ w_k·L_MCP[k]"]
    ACT --> TOT
    LM --> TOT
    MAIN -.-> INF["推理：可丢弃 MCP 模块（零额外开销），或保留以并行生成多个 chunk"]
```

图依据：论文 §4.1-§4.5 / Fig.2

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 083/571 |
| 分组 | 42 Visual / Video World Models |
| 出处 | arXiv 2026 |
| 论文 | <https://arxiv.org/abs/2606.11187> |

## 核心机制（归纳）

### 策展导读要点

Multi-chunk prediction framework enabling faster training, higher accuracy, and accelerated inference.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2606.11187) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **42 Visual / Video World Models** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Next Forcing」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **42 Visual / Video World Models**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 工程实践

- 依据 [arXiv:2606.11187](https://arxiv.org/abs/2606.11187) 核对的方法与实验设置进行设计对比；复现前需重点核实输入观测分辨率、控制频率、训练数据配比与真机硬件接口约束。

## 源码运行时序图

**不适用**（经核对 arXiv:2606.11187 PDF 全文与相关归档，截至目前论文未发布可运行的官方开源代码/训练推理脚本或仓库仅含占位 README；工程复现需依据论文方法节自建或等待官方发布）。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2606_11187_next-forcing-causal-world-modeling-with.md`](../../sources/papers/sun_awesome_wm_2606_11187_next-forcing-causal-world-modeling-with.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2606.11187>
- [arXiv PDF](https://arxiv.org/pdf/2606.11187)：已通读方法部分（实验与附录以略读为准）：§2 相关工作、§3 Preliminaries、§4 Next Forcing（§4.1-§4.5）

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2606.11187)
