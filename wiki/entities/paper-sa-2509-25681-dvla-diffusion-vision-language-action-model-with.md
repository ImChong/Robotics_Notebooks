---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2027-01-02
arxiv: "2509.25681"
venue: "arXiv 2025"
summary: "Diffusion VLA with multimodal chain-of-thought."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/sun_awesome_wm_2509_25681_dvla-diffusion-vision-language-action-mo.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
original: ../../sources/papers/sun_awesome_wm_2509_25681_dvla-diffusion-vision-language-action-mo.md
authors:
  - "Junjie Wen"
  - "Minjie Zhu"
  - "Jiaming Liu"
  - "Zhiyuan Liu"
  - "Yicun Yang"
  - "Linfeng Zhang"
  - "Shanghang Zhang"
  - "Yichen Zhu"
  - "Yi Xu"
---

# dVLA

**dVLA: Diffusion Vision-Language-Action Model with Multimodal Chain-of-Thought** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 217/571** 篇，分组 **62 Joint WAM & Unified VLA-World Models**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2509.25681v2 作者元数据](https://arxiv.org/abs/2509.25681v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

Diffusion VLA with multimodal chain-of-thought.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Diffusion VLA with multimodal chain-of-thought.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    IMG["多视角观测图像 o"] --> TOK1["MAGVIT-v2 图像 token"]
    LANG["语言指令 l"] --> TOK2["LLaDA 文本 tokenizer"]
    STATE["机器人状态 s（离散化为文本 token）"] --> TOK2
    TOK1 --> SEQ["统一离散 token 序列<br/>[o, l, s | o_goal, r, a_chunk]"]
    TOK2 --> SEQ
    SEQ --> MMADA["dVLA：基于 MMaDA 初始化的离散扩散模型<br/>训练：随机掩码各模态 token，仅对被掩码位置算损失 L_unify"]
    MMADA --> COT1["视觉 CoT：子目标图像 o_goal"]
    MMADA --> COT2["文本 CoT：推理 / 子任务 r"]
    COT1 --> ACT["动作 token a_chunk"]
    COT2 --> ACT
    ACT --> DETOK["Fast tokenizer 解码<br/>得到连续动作块并执行"]
    ACC["加速：前缀注意力掩码（两块 [o,l,s] 与 [o_goal,r,a_chunk]）<br/>+ dLLM-Cache KV 缓存"] -.-> MMADA
```

图依据：论文 §3.1–§3.4（式 1、Fig.1 架构、多模态 CoT 序列格式）；末端 Fast tokenizer 解码为连续动作按 §3.1/§3.5 的 tokenization 与去归一化描述归纳。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 217/571 |
| 分组 | 62 Joint WAM & Unified VLA-World Models |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2509.25681> |

## 核心机制（归纳）

### 策展导读要点

Diffusion VLA with multimodal chain-of-thought.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2509.25681) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **62 Joint WAM & Unified VLA-World Models** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「dVLA」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **62 Joint WAM & Unified VLA-World Models**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **多模态 CoT 协同训练梯度冲突缓解**：依据 `arXiv:2509.25681`，dVLA 在离散扩散架构下统一视觉感知生成、语言思维链与机器人动作预测；原文指出视文数据与动作数据的联合训练存在显著梯度冲突，落地须谨慎调节梯度屏蔽或损失调度比例（清单未绑定源码仓）。

## 源码运行时序图

> 不适用：本条目为基于 `arXiv:2509.25681` 的论文实体节点，清单元数据未绑定可运行官方源码仓库，无源码入口可供绘制运行时序图。

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2509_25681_dvla-diffusion-vision-language-action-mo.md`](../../sources/papers/sun_awesome_wm_2509_25681_dvla-diffusion-vision-language-action-mo.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2509.25681>
- [arXiv PDF](https://arxiv.org/pdf/2509.25681)：已通读方法部分（实验与附录以略读为准）：§3.1–§3.5 方法与实验设定

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2509.25681)
