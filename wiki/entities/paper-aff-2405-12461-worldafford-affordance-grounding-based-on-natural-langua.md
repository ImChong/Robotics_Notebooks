---
type: entity
tags: [paper, curated-index, awesome-affordance-learning, affordance-learning, embodied-ai]
status: complete
updated: 2026-12-10
project_id: aff-worldafford-affordance-grounding-based-on-natural-langua
arxiv: "2405.12461"
venue: "ICTAI 2024"
summary: "ICTAI 2024 的 affordance 论文，清单分组：Reasoning（Reasoning Subcategory: Language-Centric Affordance Reasoning）。"
related:
  - ../entities/paper-affordance-learning-embodied-ai-survey.md
  - ../overview/affordance-awesome-technology-map.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
sources:
  - ../../sources/papers/affordance_awesome_worldafford-affordance-grounding-based-on-natural-langua.md
  - ../../sources/papers/affordance_awesome_catalog.md
  - ../../sources/repos/awesome-affordance-learning.md
original: ../../sources/papers/affordance_awesome_worldafford-affordance-grounding-based-on-natural-langua.md
---

# WorldAfford

**WorldAfford: Affordance Grounding based on Natural Language Instructions**（ICTAI 2024）收录于 [Awesome-Affordance-Learning](https://github.com/hq-King/Awesome-Affordance-Learning)，属于具身 AI affordance 学习综述的配套论文清单。本页是 **清单索引**：给出它在综述分类里的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

WorldAfford: Affordance Grounding based on Natural Language Instructions——在清单中归入 **Reasoning（Reasoning Subcategory: Language-Centric Affordance Reasoning）**（方法流程见下方「流程总览」）。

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
    I["输入：自然语言指令 t + 场景图像 I"] --> OR["Object-Oriented Reasoning Prompting<br/>(LLM, GPT-4) 输出 k 个候选物体类别 O"]
    OR --> FL["filter 函数：去除多余解释文字"]
    FL --> AR["Action-Oriented Reasoning Prompting<br/>从预定义谓词表 lp 选谓词，得子动作集 A"]
    I --> SAM["SAM：生成 N 个分割 mask"]
    SAM --> CLIP["CLIP：mask 区域与物体类别算相似度<br/>概率高于阈值的为有效 mask"]
    FL --> CLIP
    CLIP --> FV["有效 mask 构成 full-view 前景掩码"]
    FV --> MASK["掩码屏蔽背景后的图像"]
    I --> MASK
    MASK --> DINO["DINO-ViT（含 WCB 加权上下文广播）"]
    DINO --> TL["Transformation Layer：前馈层 + 两层卷积"]
    TL --> HEAD["1x1 卷积 → 各动作类别的 affordance map"]
    AR --> AGG["聚合 LLM 给出的动作类别对应的 map 并归一化到 0-1"]
    HEAD --> AGG
    AGG --> OUT["输出：affordance map"]
```

图依据：论文 §4 / Fig.5（框架）、§4.1-4.3（Eq.1-4）。

## 核心信息

| 字段 | 内容 |
|------|------|
| 出处 | ICTAI 2024 |
| 方法名（清单标注） | WorldAfford |
| 分组 1 | Reasoning · Reasoning Subcategory: Language-Centric Affordance Reasoning |
| 论文 | <https://arxiv.org/abs/2405.12461> |

## 核心机制（归纳）

清单本身只给出标题、出处与分类标签；方法流程见上方「流程总览」，实验细节请读 [原文](https://arxiv.org/abs/2405.12461)。

## 评测与指标

- 本页没有搬运原文的 benchmark 与实机指标；评测口径以 [原文](https://arxiv.org/abs/2405.12461) 为准。
- 综述本身不提供跨论文性能排名（见 [综述实体页](../entities/paper-affordance-learning-embodied-ai-survey.md)），不同设置下的数字不可直接比较。

## 与其他工作对比

- 本页不做与具体基线的数值对比；同分组横向对照见 [技术地图](../overview/affordance-awesome-technology-map.md)。
- 若站内另有这篇的深读页，以那一页为准。

## 结论

**本页只提供「WorldAfford」在 affordance 综述清单中的坐标与原文入口，不能替代原文。**

- 可确证的有标题、出处与分类标签，以及「流程总览」所述方法流程（依据论文方法部分）；实验结果未经本页核实。
- 开源状态清单未标注，入库时未打开项目页核查，复现前请自行确认。
- 要深读：从原文入手，再回综述实体页对照 perception → reasoning → action 的位置。

## 工程实践

- **复现定位：** 已核对论文全文文本（`/tmp/b9_pdfs/2405.12461.txt`）；当前条目的原始论文/目录档案未附带可直接运行且经验证的独立官方代码仓库（或仓库尚未开源），实际工程集成建议结合原文架构图自建模块并用本库相关可运行基线交叉对比。

### 源码运行时序图

**不适用**：已核对论文全文文本（`/tmp/b9_pdfs/2405.12461.txt`），原文与 `awesome-affordance-learning` 索引页未提供可独立下载运行并对齐的开源入口仓库（或作者尚未释出可运行源码），故不生成源码运行时序图。

## 局限与风险：常见误区

1. 不要把分类标签当作论文结论；标签来自清单维护者的归类。
2. 不要把本页当作方法证明；它只是清单入口。

## 关联页面

- [Affordance 学习综述](../entities/paper-affordance-learning-embodied-ai-survey.md)
- [Awesome-Affordance-Learning 技术地图](../overview/affordance-awesome-technology-map.md)
- [vla.md](../methods/vla.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/affordance_awesome_worldafford-affordance-grounding-based-on-natural-langua.md`](../../sources/papers/affordance_awesome_worldafford-affordance-grounding-based-on-natural-langua.md) — 本条目策展摘录
- [`sources/papers/affordance_awesome_catalog.md`](../../sources/papers/affordance_awesome_catalog.md) — 列表总表
- [`sources/repos/awesome-affordance-learning.md`](../../sources/repos/awesome-affordance-learning.md)
- 论文：<https://arxiv.org/abs/2405.12461>
- [arXiv PDF](https://arxiv.org/pdf/2405.12461)：已通读方法部分（实验与附录以略读为准）：§1 引言、§3 任务定义、§4.1 ARCoT 提示、§4.2 零样本多物体接地、§4.3 affordance 区域定位、§5.1-5.2 训练与实现细节

## 推荐继续阅读

- [Awesome-Affordance-Learning 仓库](https://github.com/hq-King/Awesome-Affordance-Learning)
- [原文](https://arxiv.org/abs/2405.12461)
