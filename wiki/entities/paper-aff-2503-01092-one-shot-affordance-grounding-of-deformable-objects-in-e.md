---
type: entity
tags: [paper, curated-index, awesome-affordance-learning, affordance-learning, embodied-ai]
status: complete
updated: 2026-12-10
project_id: aff-one-shot-affordance-grounding-of-deformable-objects-in-e
arxiv: "2503.01092"
venue: "IROS 2025"
summary: "IROS 2025 的 affordance 论文，清单分组：Perception（Scope: Object；Perception Subcategory: Visual · Generalizable） ｜ Datasets / Benchmarks（Data Modality: image）。"
related:
  - ../entities/paper-affordance-learning-embodied-ai-survey.md
  - ../overview/affordance-awesome-technology-map.md
  - ../tasks/manipulation.md
  - ../methods/vla.md
sources:
  - ../../sources/papers/affordance_awesome_one-shot-affordance-grounding-of-deformable-objects-in-e.md
  - ../../sources/papers/affordance_awesome_catalog.md
  - ../../sources/repos/awesome-affordance-learning.md
original: ../../sources/papers/affordance_awesome_one-shot-affordance-grounding-of-deformable-objects-in-e.md
---

# OS-AGDO

**One-Shot Affordance Grounding of Deformable Objects in Egocentric Organizing Scenes**（IROS 2025）收录于 [Awesome-Affordance-Learning](https://github.com/hq-King/Awesome-Affordance-Learning)，属于具身 AI affordance 学习综述的配套论文清单。本页是 **清单索引**：给出它在综述分类里的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

One-Shot Affordance Grounding of Deformable Objects in Egocentric Organizing Scenes——在清单中归入 **Perception（Scope: Object；Perception Subcategory: Visual · Generalizable） ｜ Datasets / Benchmarks（Data Modality: image）**（清单未附方法摘要；方法流程见「流程总览」，贡献概括以原文为准）。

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

## 流程总览

```mermaid
flowchart TD
    IMG["单张 egocentric RGB 图像 Iego"] --> DINO["DINOv2 视觉编码器<br/>patch 特征 Fv + 全局 CLS token"]
    IMG --> ORB["OEKFM：ORB 特征匹配提取可变形物体关键点"]
    LBL["图像标签 L"] --> DEF
    DINO --> DEF["DefoSEM<br/>标签引导的空间门控 + 通道门控"]
    DEF --> META["CoCoOp 的 Meta-Net<br/>生成实例条件 prompt"]
    META --> CLIP["CLIP 文本编码器<br/>prompt 与 affordance 标签 → 文本嵌入 Ft"]
    DEF --> DEC["Transformer 解码器"]
    CLIP --> DEC
    DINO -. "CLS token" .-> DEC
    DEC --> FP["初始 affordance 预测 Fpred"]
    ORB --> GK["高斯核 → 关键点特征区域 M<br/>归一化到 M' ∈ [1, 2]"]
    FP --> MUL["P = Fpred ⊙ M'"]
    GK --> MUL
    MUL --> OUT["clamp 到 [0, 1] → 最终预测 Pfinal"]
```

图依据：论文 §III 概述 / Fig.2、§III-A DefoSEM、§III-B OEKFM、§III-C Instance-conditional Prompt

## 核心信息

| 字段 | 内容 |
|------|------|
| 出处 | IROS 2025 |
| 方法名（清单标注） | OS-AGDO |
| 分组 1 | Perception · Scope: Object；Perception Subcategory: Visual · Generalizable |
| 分组 2 | Datasets / Benchmarks · Data Modality: image |
| 论文 | <https://arxiv.org/abs/2503.01092> |

## 核心机制（归纳）

清单只给出标题、出处与分类标签，**没有**方法摘要；方法流程见上方「流程总览」（仅画论文方法部分明确写出的模块与数据流，不含推测），训练细节与实验请读 [原文](https://arxiv.org/abs/2503.01092)。

## 评测与指标

- 本页没有搬运原文的 benchmark 与实机指标；评测口径以 [原文](https://arxiv.org/abs/2503.01092) 为准。
- 综述本身不提供跨论文性能排名（见 [综述实体页](../entities/paper-affordance-learning-embodied-ai-survey.md)），不同设置下的数字不可直接比较。

## 与其他工作对比

- 本页不做与具体基线的数值对比；同分组横向对照见 [技术地图](../overview/affordance-awesome-technology-map.md)。
- 若站内另有这篇的深读页，以那一页为准。

## 结论

**本页只提供「OS-AGDO」在 affordance 综述清单中的坐标与原文入口，不能替代原文。**

- 可确证的有标题、出处与分类标签，以及「流程总览」所述方法流程（依据论文方法部分）；实验结果未经本页核实。
- 开源状态清单未标注，入库时未打开项目页核查，复现前请自行确认。
- 要深读：从原文入手，再回综述实体页对照 perception → reasoning → action 的位置。

## 工程实践

- **官方代码与运行检查：** 官方实现位于 <https://github.com/Dikay1/OS-AGDO>，已完成仓库目录、README 与核心入口脚本静态核对；使用前须自行准备对应数据集与预训练权重并确认各下游依赖许可。

### 源码运行时序图

依据 `Dikay1/OS-AGDO` `README.md`、`train.py` 与 `models/clip/`，展示针对可变形物体第一人称场景的单样本 Affordance 定位训练与测试流程。

```mermaid
sequenceDiagram
  autonumber
  participant Entry as "train.py / test.py (--model_file)"
  participant Data as "dataset/{one-shot-seen,Seen} (AGDDO15)"
  participant Model as "CLIP + DefoSEM + OEKFM + 实例条件提示"
  Entry->>Data: 加载单样本参考与可变形物体整理图像
  Entry->>Model: 提取 CLIP 语义特征并经过 DefoSEM 局部增强与 ORB 关键点融合
  Model-->>Entry: 预测 Affordance 热图并计算 KLD/SIM/NSS 指标
```

## 局限与风险：常见误区

1. 不要把分类标签当作论文结论；标签来自清单维护者的归类。
2. 不要把本页当作方法证明；它只是清单入口。

## 关联页面

- [Affordance 学习综述](../entities/paper-affordance-learning-embodied-ai-survey.md)
- [Awesome-Affordance-Learning 技术地图](../overview/affordance-awesome-technology-map.md)
- [manipulation.md](../tasks/manipulation.md)、[vla.md](../methods/vla.md)

## 参考来源

- [`sources/papers/affordance_awesome_one-shot-affordance-grounding-of-deformable-objects-in-e.md`](../../sources/papers/affordance_awesome_one-shot-affordance-grounding-of-deformable-objects-in-e.md) — 本条目策展摘录
- [`sources/papers/affordance_awesome_catalog.md`](../../sources/papers/affordance_awesome_catalog.md) — 列表总表
- [`sources/repos/awesome-affordance-learning.md`](../../sources/repos/awesome-affordance-learning.md)
- 论文：<https://arxiv.org/abs/2503.01092>
- [arXiv PDF](https://arxiv.org/pdf/2503.01092)：已通读方法部分（实验与附录以略读为准）：§III（概述、DefoSEM、OEKFM、Instance-conditional Prompt）；§IV 数据集 AGDDO15 与 §V 实验仅略读

## 推荐继续阅读

- [Awesome-Affordance-Learning 仓库](https://github.com/hq-King/Awesome-Affordance-Learning)
- [原文](https://arxiv.org/abs/2503.01092)
