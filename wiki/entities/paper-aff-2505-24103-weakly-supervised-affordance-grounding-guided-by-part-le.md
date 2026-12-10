---
type: entity
tags: [paper, curated-index, awesome-affordance-learning, affordance-learning, embodied-ai]
status: complete
updated: 2026-12-10
project_id: aff-weakly-supervised-affordance-grounding-guided-by-part-le
arxiv: "2505.24103"
venue: "arXiv 2025"
summary: "arXiv 2025 的 affordance 论文，清单分组：Perception（Scope: Object；Perception Subcategory: Visual）。"
related:
  - ../entities/paper-affordance-learning-embodied-ai-survey.md
  - ../overview/affordance-awesome-technology-map.md
  - ../tasks/manipulation.md
  - ../methods/vla.md
sources:
  - ../../sources/papers/affordance_awesome_weakly-supervised-affordance-grounding-guided-by-part-le.md
  - ../../sources/papers/affordance_awesome_catalog.md
  - ../../sources/repos/awesome-affordance-learning.md
original: ../../sources/papers/affordance_awesome_weakly-supervised-affordance-grounding-guided-by-part-le.md
---

# Weakly-Supervised Affordance Grounding Guided by Part-Level Semantic Priors

**Weakly-Supervised Affordance Grounding Guided by Part-Level Semantic Priors**（arXiv 2025）收录于 [Awesome-Affordance-Learning](https://github.com/hq-King/Awesome-Affordance-Learning)，属于具身 AI affordance 学习综述的配套论文清单。本页是 **清单索引**：给出它在综述分类里的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Weakly-Supervised Affordance Grounding Guided by Part-Level Semantic Priors——在清单中归入 **Perception（Scope: Object；Perception Subcategory: Visual）**（清单未附方法摘要；方法流程见「流程总览」，贡献概括以原文为准）。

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
flowchart TB
  subgraph PL["伪标签生成（§3.3）"]
    OA["物体类别 o + affordance 类别 a"] --> PM["映射 P(o, a) 为部件名<br/>人工定义，仅用于生成伪标签"]
    PM --> VLP["VLpart 检测部件框"]
    VLP --> SAM1["SAM 以框为提示得 mask"]
    SAM1 --> HPL["伪标签热图 Hpl"]
  end
  subgraph RF["伪标签精炼（§3.5）"]
    EX1["利用 exo 图中交互区域被人遮挡的线索<br/>Lpretrain 单独训练一个阶段"] --> MP2["mask 预测<br/>再用 SAM 自动 mask 后处理"]
    MP2 --> HR["精炼伪标签 Hpl-refined"]
  end
  HPL -.->|"Hpl 不可靠时由精炼结果替代"| HR
  subgraph TR["训练（§3.2、3.4、3.6）"]
    EGO["ego 图像"] --> EV["CLIP 视觉编码器 → FV_ego"]
    Q["affordance query a"] --> ET["CLIP 文本编码器 → fT"]
    EV -->|"类别 token"| RS["Reasoning Module<br/>两个 MLP 先预测物体再预测部件特征，加到 fT"]
    ET --> RS
    RS --> FU["cross-modal fuser<br/>文本为 query、图像为 key/value"]
    EV --> FU
    FU -->|"fA"| DEC["SAM 式 decoder"]
    EV --> DEC
    DEC --> HP["预测热图 Hpred"]
    EXO["exo 图像（同物体同 affordance）"] --> XV["CLIP 视觉编码器 + 物体 mask 的 masked average pooling → fE"]
    XV -->|"Lalign 与 Lexo-cls"| FU
  end
  HR -->|"L_KL 监督"| HP
```

图依据：论文 §3.2–3.6 / Fig.2

## 核心信息

| 字段 | 内容 |
|------|------|
| 出处 | arXiv 2025 |
| 方法名（清单标注） | - |
| 分组 1 | Perception · Scope: Object；Perception Subcategory: Visual |
| 论文 | <https://arxiv.org/abs/2505.24103> |

## 核心机制（归纳）

清单本身只给出标题、出处与分类标签，**没有**方法摘要；方法流程见上方「流程总览」（依据论文方法部分，只画论文明确写出的模块与数据流）。完整机制与实验请读 [原文](https://arxiv.org/abs/2505.24103)。

## 评测与指标

- 本页没有搬运原文的 benchmark 与实机指标；评测口径以 [原文](https://arxiv.org/abs/2505.24103) 为准。
- 综述本身不提供跨论文性能排名（见 [综述实体页](../entities/paper-affordance-learning-embodied-ai-survey.md)），不同设置下的数字不可直接比较。

## 与其他工作对比

- 本页不做与具体基线的数值对比；同分组横向对照见 [技术地图](../overview/affordance-awesome-technology-map.md)。
- 若站内另有这篇的深读页，以那一页为准。

## 结论

**本页只提供「Weakly-Supervised Affordance Grounding Guided by Part-Level Semantic Priors」在 affordance 综述清单中的坐标与原文入口，不能替代原文。**

- 可确证的有标题、出处与分类标签，以及「流程总览」所述方法流程（依据论文方法部分）；实验结果未经本页核实。
- 开源状态清单未标注，入库时未打开项目页核查，复现前请自行确认。
- 要深读：从原文入手，再回综述实体页对照 perception → reasoning → action 的位置。

## 工程实践

- **官方代码与运行检查：** 官方实现位于 <https://github.com/woyut/WSAG-PLSP>，已完成仓库目录、README 与核心入口脚本静态核对；使用前须自行准备对应数据集与预训练权重并确认各下游依赖许可。

### 源码运行时序图

依据 `woyut/WSAG-PLSP` `codes/train.py`、`codes/PL_refinement/pl_refine_train.py`、`codes/models/encoder_clip.py` 与 `codes/eval.py`，展示部件级语义先验与伪标签细化的弱监督训练链路。

```mermaid
sequenceDiagram
  autonumber
  participant Train as "codes/train.py (--config seen|unseen.yaml)"
  participant Refine as "codes/PL_refinement/pl_refine_train.py"
  participant CLIP as "codes/models/encoder_clip.py (ViT-B/16)"
  participant Eval as "codes/eval.py"
  Train->>CLIP: 提取外视角交互对象与文本语义先验特征
  Train->>Refine: 结合初始与细化伪标签优化部件级定位区域
  Refine-->>Eval: 在 seen / unseen 划分上输出弱监督热图评分
```

## 局限与风险：常见误区

1. 不要把分类标签当作论文结论；标签来自清单维护者的归类。
2. 不要把本页当作方法证明；它只是清单入口。

## 关联页面

- [Affordance 学习综述](../entities/paper-affordance-learning-embodied-ai-survey.md)
- [Awesome-Affordance-Learning 技术地图](../overview/affordance-awesome-technology-map.md)
- [manipulation.md](../tasks/manipulation.md)、[vla.md](../methods/vla.md)

## 参考来源

- [`sources/papers/affordance_awesome_weakly-supervised-affordance-grounding-guided-by-part-le.md`](../../sources/papers/affordance_awesome_weakly-supervised-affordance-grounding-guided-by-part-le.md) — 本条目策展摘录
- [`sources/papers/affordance_awesome_catalog.md`](../../sources/papers/affordance_awesome_catalog.md) — 列表总表
- [`sources/repos/awesome-affordance-learning.md`](../../sources/repos/awesome-affordance-learning.md)
- 论文：<https://arxiv.org/abs/2505.24103>
- [arXiv PDF](https://arxiv.org/pdf/2505.24103)：已通读方法部分（实验与附录以略读为准）：§3 方法（3.1–3.6）、§4.1–4.2 数据集与实现细节

## 推荐继续阅读

- [Awesome-Affordance-Learning 仓库](https://github.com/hq-King/Awesome-Affordance-Learning)
- [原文](https://arxiv.org/abs/2505.24103)
