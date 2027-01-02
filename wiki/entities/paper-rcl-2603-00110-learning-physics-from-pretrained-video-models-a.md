---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2603.00110"
venue: "ICMR 2026"
summary: "RCL Awesome WAM 清单收录（WAMs）；细节以原文 PDF / 项目页为准。"
original: ../../sources/papers/rcl_awesome_wam_2603_00110_learning-physics-from-pretrained-video-m.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2603_00110_learning-physics-from-pretrained-video-m.md
  - ../../sources/papers/rcl_awesome_wam_catalog.md
  - ../../sources/repos/awesome-world-action-models-rcl.md
related:
  - paper-rcl-wam-robot-learning-control-survey.md
  - ../overview/rcl-awesome-wam-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
authors:
  - "Zijian Song"
  - "Qichang Li"
  - "Sihan Qin"
  - "Yuhao Chen"
  - "Tianshui Chen"
  - "Liang Lin"
  - "Guangrun Wang"
institutions: [gdut, sysu]
---

# Learning Physics from Pretrained Video Models

**Learning Physics from Pretrained Video Models: A Multimodal Continuous and Sequential World Interaction Models for Robotic Manipulation** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 411/564** 篇，分组 **WAMs**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2603.00110v2 作者元数据](https://arxiv.org/abs/2603.00110v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

> 机构署名复核（2027-01-02）：[arXiv:2603.00110v2 同版本原文署名区](https://arxiv.org/html/2603.00110v2)，核对论文标题；明确匹配的已注册机构：Guangdong University of Technology、Sun Yat-sen University。仅归一正式署名，不从邮箱、经费、产品名推断；未核定其他机构与逐作者关系。

## 一句话定义

RCL Awesome WAM 清单收录（WAMs）；细节以原文 PDF / 项目页为准。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- RCL Awesome WAM 清单收录（WAMs）；细节以原文 PDF / 项目页为准。
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    IN["输入：任务指令 l + 历史图像 O + 历史动作块 A"] --> TK["Tokenizer：冻结 Phi 语言模型 → 语言 token；冻结 3D-VAE → 帧 token；MLP → 动作 token"]
    TK --> PT["拼接为 physical token P_n = [帧 token ; 动作 token]（动作侧前置 BOA token）"]
    PT --> TR["Causal Transformer（承自 NOVA，LoRA 微调）：帧块内全注意力、动作时间因果"]
    TR --> Z["条件向量 Z_n"]
    Z --> FD["Frame Diffusion 去噪 → 预测下一帧"]
    Z --> AD["Action-DiT 去噪（cross-attention 注入 Z_n，L-MTP 并行预测 3 个 token）→ 动作块 A_N"]
    AD --> EX["只执行第一个预测 token，其余作 lookahead 条件"]
    EX --> ENV["环境执行并返回新观测，重新编码接入序列（KV cache）"]
    ENV --> TK
```

图依据：论文 §4.1–4.5 / Fig.1、Fig.2、Fig.3（「环境返回观测并重新编码」回路依据 Fig.1 的闭环描述）

## 核心机制（归纳）

### 策展导读要点

RCL Awesome WAM 清单收录（WAMs）；细节以原文 PDF / 项目页为准。

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 411/564 |
| 分组 | WAMs |
| 出处 | ICMR 2026 |
| 论文 | <https://dl.acm.org/doi/10.1145/3805622.3810752> |
| 子类 / 象限 | 视觉规划与IDM · 高效推理与实时控制 · Q2 · One Model × IDM |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://dl.acm.org/doi/10.1145/3805622.3810752) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **WAMs** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Learning Physics from Pretrained Video Models」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **WAMs**，以及 Contribution 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 常见误区与局限

1. 不要把 Awesome 条目的 Contribution 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World-Action Models（RCL）](paper-rcl-wam-robot-learning-control-survey.md)
- 技术地图：[RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/rcl_awesome_wam_2603_00110_learning-physics-from-pretrained-video-m.md`](../../sources/papers/rcl_awesome_wam_2603_00110_learning-physics-from-pretrained-video-m.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://dl.acm.org/doi/10.1145/3805622.3810752>
- [arXiv PDF](https://arxiv.org/pdf/2603.00110)：已通读方法部分（实验与附录以略读为准）：摘要、§1–§3 相关工作与预备知识、§4 方法（4.1–4.5）、§5.1 仿真实验设定

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://dl.acm.org/doi/10.1145/3805622.3810752)
