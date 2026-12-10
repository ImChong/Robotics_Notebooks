---
type: entity
tags: [paper, curated-index, awesome-affordance-learning, affordance-learning, embodied-ai]
status: complete
updated: 2026-12-10
project_id: aff-one-shot-open-affordance-learning-with-foundation-models
arxiv: "2311.17776"
venue: "CVPR 2024"
summary: "CVPR 2024 的 affordance 论文，清单分组：Perception（Scope: Object；Perception Subcategory: Visual · Generalizable）。"
related:
  - ../entities/paper-affordance-learning-embodied-ai-survey.md
  - ../overview/affordance-awesome-technology-map.md
  - ../tasks/manipulation.md
  - ../methods/vla.md
sources:
  - ../../sources/papers/affordance_awesome_one-shot-open-affordance-learning-with-foundation-models.md
  - ../../sources/papers/affordance_awesome_catalog.md
  - ../../sources/repos/awesome-affordance-learning.md
original: ../../sources/papers/affordance_awesome_one-shot-open-affordance-learning-with-foundation-models.md
---

# OOAL

**One-Shot Open Affordance Learning with Foundation Models**（CVPR 2024）收录于 [Awesome-Affordance-Learning](https://github.com/hq-King/Awesome-Affordance-Learning)，属于具身 AI affordance 学习综述的配套论文清单。本页是 **清单索引**：给出它在综述分类里的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

One-Shot Open Affordance Learning with Foundation Models——在清单中归入 **Perception（Scope: Object；Perception Subcategory: Visual · Generalizable）**（清单未附方法摘要；方法流程见「流程总览」，贡献概括以原文为准）。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Affordance | Action possibility (Gibson) | 环境/物体对 agent 提供的可交互机会 |
| HOI | Human-Object Interaction | 人–物交互，常作 affordance 监督来源 |
| VLM | Vision-Language Model | 视觉–语言模型，用于 affordance 推理与接地 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |

## 为什么重要

- 综述把 affordance 学习拆成感知、推理、引导动作三段（见 [综述实体页](../entities/paper-affordance-learning-embodied-ai-survey.md)），本条目是其中一段的代表文献之一。
- 可顺着 [技术地图](../overview/affordance-awesome-technology-map.md) 的同分组条目横向阅读同方向工作。

## 核心信息

| 字段 | 内容 |
|------|------|
| 出处 | CVPR 2024 |
| 方法名（清单标注） | OOAL |
| 分组 1 | Perception · Scope: Object；Perception Subcategory: Visual · Generalizable |
| 论文 | <https://arxiv.org/abs/2311.17776> |

## 流程总览

```mermaid
flowchart TD
  IMG["输入图像"] --> VE["DINOv2 视觉编码器<br/>稠密 patch 特征 + CLS token"]
  VE --> MF["多层特征融合<br/>取最后 j 层, 线性投影后可学习权重 alpha 加权求和"]
  MF --> EM["Embedder: 单层 MLP 对齐维度"]
  LBL["affordance 标签"] --> PL["文本提示学习 CoOp<br/>p 个可学习上下文向量, CLIP 文本编码器不微调"]
  PL --> TE["文本 embedding F_t"]
  EM --> DEC
  TE --> DEC["CLS 引导 Transformer 解码器 (t 层)<br/>文本为 Query, 视觉为 Key/Value<br/>CLS 生成 M_cls 约束 masked cross-attention"]
  VE -->|"CLS token"| DEC
  DEC --> OUT["解码输出 与 原始视觉特征 做矩阵乘"]
  EM --> OUT
  OUT --> PRED["affordance 分割预测<br/>BCE 损失训练"]
  PRED -.->|"推理: 新物体 / 新 affordance 文本"| TE
```

图依据：论文 §4.1–4.2 / Fig.3。

## 核心机制（归纳）

来源清单只给出标题、出处与分类标签，没有方法摘要；网络结构以上方「流程总览」为准（依据论文 §4.1–4.2 全文），训练细节与实验请读 [原文](https://arxiv.org/abs/2311.17776)。

## 评测与指标

- 本页没有搬运原文的 benchmark 与实机指标；评测口径以 [原文](https://arxiv.org/abs/2311.17776) 为准。
- 综述本身不提供跨论文性能排名（见 [综述实体页](../entities/paper-affordance-learning-embodied-ai-survey.md)），不同设置下的数字不可直接比较。

## 与其他工作对比

- 本页不做与具体基线的数值对比；同分组横向对照见 [技术地图](../overview/affordance-awesome-technology-map.md)。
- 若站内另有这篇的深读页，以那一页为准。

## 结论

**本页只提供「OOAL」在 affordance 综述清单中的坐标与原文入口，不能替代原文。**

- 可确证的有标题、出处与分类标签，以及「流程总览」所述方法流程（依据论文方法部分）；实验结果未经本页核实。
- 开源状态清单未标注，入库时未打开项目页核查，复现前请自行确认。
- 要深读：从原文入手，再回综述实体页对照 perception → reasoning → action 的位置。

## 工程实践

- **复现定位：** 已核对论文全文文本（`/tmp/b9_pdfs/2311.17776.txt`）；当前条目的原始论文/目录档案未附带可直接运行且经验证的独立官方代码仓库（或仓库尚未开源），实际工程集成建议结合原文架构图自建模块并用本库相关可运行基线交叉对比。

### 源码运行时序图

**不适用**：已核对论文全文文本（`/tmp/b9_pdfs/2311.17776.txt`），原文与 `awesome-affordance-learning` 索引页未提供可独立下载运行并对齐的开源入口仓库（或作者尚未释出可运行源码），故不生成源码运行时序图。

## 局限与风险：常见误区

1. 不要把分类标签当作论文结论；标签来自清单维护者的归类。
2. 不要把本页当作方法证明；它只是清单入口。

## 关联页面

- [Affordance 学习综述](../entities/paper-affordance-learning-embodied-ai-survey.md)
- [Awesome-Affordance-Learning 技术地图](../overview/affordance-awesome-technology-map.md)
- [manipulation.md](../tasks/manipulation.md)、[vla.md](../methods/vla.md)

## 参考来源

- [`sources/papers/affordance_awesome_one-shot-open-affordance-learning-with-foundation-models.md`](../../sources/papers/affordance_awesome_one-shot-open-affordance-learning-with-foundation-models.md) — 本条目策展摘录
- [`sources/papers/affordance_awesome_catalog.md`](../../sources/papers/affordance_awesome_catalog.md) — 列表总表
- [`sources/repos/awesome-affordance-learning.md`](../../sources/repos/awesome-affordance-learning.md)
- 论文：<https://arxiv.org/abs/2311.17776>
- arXiv PDF：<https://arxiv.org/pdf/2311.17776>（已通读方法部分（实验与附录以略读为准）：方法 §4、实验 §5）

## 推荐继续阅读

- [Awesome-Affordance-Learning 仓库](https://github.com/hq-King/Awesome-Affordance-Learning)
- [原文](https://arxiv.org/abs/2311.17776)
