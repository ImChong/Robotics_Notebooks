---
type: entity
tags: [paper, curated-index, awesome-affordance-learning, affordance-learning, embodied-ai]
status: complete
updated: 2026-12-10
project_id: aff-affordvla-injecting-affordance-representations-into-visi
arxiv: "2605.17517"
venue: "arXiv 2026"
summary: "arXiv 2026 的 affordance 论文，清单分组：Action（Architecture: E2E；Affordance Usage: implicit；Action Subcategory: Integrated policy · Implicit representation）。"
related:
  - ../entities/paper-affordance-learning-embodied-ai-survey.md
  - ../overview/affordance-awesome-technology-map.md
  - ../tasks/manipulation.md
  - ../methods/imitation-learning.md
sources:
  - ../../sources/papers/affordance_awesome_affordvla-injecting-affordance-representations-into-visi.md
  - ../../sources/papers/affordance_awesome_catalog.md
  - ../../sources/repos/awesome-affordance-learning.md
original: ../../sources/papers/affordance_awesome_affordvla-injecting-affordance-representations-into-visi.md
---

# AffordVLA

**AffordVLA: Injecting Affordance Representations into Vision-Language-Action Models via Implicit Feature Alignment**（arXiv 2026）收录于 [Awesome-Affordance-Learning](https://github.com/hq-King/Awesome-Affordance-Learning)，属于具身 AI affordance 学习综述的配套论文清单。本页是 **清单索引**：给出它在综述分类里的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

AffordVLA: Injecting Affordance Representations into Vision-Language-Action Models via Implicit Feature Alignment——在清单中归入 **Action（Architecture: E2E；Affordance Usage: implicit；Action Subcategory: Integrated policy · Implicit representation）**（清单未附方法摘要；方法流程见「流程总览」，贡献概括以原文为准）。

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
    IN["RGB 观测 I_t + 语言指令 l_t + 机器人状态 s_t"]
    subgraph T["Zero-shot Affordance Teacher（仅训练时使用，冻结）"]
        P["多模态任务解析 Qwen3-VL<br/>生成部件级概念 prompt p_t"] --> PE["开放词表 affordance 感知<br/>SAM3 感知编码器 + Affordance Fusion Encoder"]
        PE --> Z["affordance 视觉表征 Z_aff<br/>+ 像素级预测 M_aff"]
    end
    IN --> P
    subgraph U["Understanding Expert（π0.5 的 VLM 主干）"]
        V["视觉编码器 / 文本 token / 状态 token"] --> C["VLM Transformer<br/>输出上下文 C_t"]
    end
    IN --> V
    C -->|中间层视觉特征<br/>Resize + Norm + 两层 MLP| AL["表征对齐<br/>最大化余弦相似度 L_align"]
    Z -->|对齐目标 Z_aff + 位置嵌入| AL
    C --> AE["Action Expert<br/>conditional flow matching"]
    AE --> A["动作块 A_t，损失 L_action"]
    AL -.-> LT["总损失 L_action + λ·L_align"]
    A -.-> LT
    C --> INF["推理：去掉 teacher，沿用标准 VLA 流程"]
```

图依据：论文 §III-A Architecture Overview / §III-B Zero-Shot Affordance Teacher / §III-C Implicit Affordance Representation Alignment / Fig.2–3。

## 核心信息

| 字段 | 内容 |
|------|------|
| 出处 | arXiv 2026 |
| 方法名（清单标注） | AffordVLA |
| 分组 1 | Action · Architecture: E2E；Affordance Usage: implicit；Action Subcategory: Integrated policy · Implicit representation |
| 论文 | <https://arxiv.org/abs/2605.17517> |

## 核心机制（归纳）

清单只给出标题、出处与分类标签，没有方法摘要；网络结构与流程见上方「流程总览」（依据论文方法部分），训练细节与实验请读 [原文](https://arxiv.org/abs/2605.17517)。

## 评测与指标

- 本页没有搬运原文的 benchmark 与实机指标；评测口径以 [原文](https://arxiv.org/abs/2605.17517) 为准。
- 综述本身不提供跨论文性能排名（见 [综述实体页](../entities/paper-affordance-learning-embodied-ai-survey.md)），不同设置下的数字不可直接比较。

## 与其他工作对比

- 本页不做与具体基线的数值对比；同分组横向对照见 [技术地图](../overview/affordance-awesome-technology-map.md)。
- 若站内另有这篇的深读页，以那一页为准。

## 结论

**本页只提供「AffordVLA」在 affordance 综述清单中的坐标与原文入口，不能替代原文。**

- 可确证的有标题、出处与分类标签，以及「流程总览」所述方法流程（依据论文方法部分）；实验结果未经本页核实。
- 开源状态清单未标注，入库时未打开项目页核查，复现前请自行确认。
- 要深读：从原文入手，再回综述实体页对照 perception → reasoning → action 的位置。

## 工程实践

- **复现定位：** 已核对论文全文文本（`/tmp/b9_pdfs/2605.17517.txt`）；当前条目的原始论文/目录档案未附带可直接运行且经验证的独立官方代码仓库（或仓库尚未开源），实际工程集成建议结合原文架构图自建模块并用本库相关可运行基线交叉对比。

### 源码运行时序图

**不适用**：已核对论文全文文本（`/tmp/b9_pdfs/2605.17517.txt`），原文与 `awesome-affordance-learning` 索引页未提供可独立下载运行并对齐的开源入口仓库（或作者尚未释出可运行源码），故不生成源码运行时序图。

## 局限与风险：常见误区

1. 不要把分类标签当作论文结论；标签来自清单维护者的归类。
2. 不要把本页当作方法证明；它只是清单入口。

## 关联页面

- [Affordance 学习综述](../entities/paper-affordance-learning-embodied-ai-survey.md)
- [Awesome-Affordance-Learning 技术地图](../overview/affordance-awesome-technology-map.md)
- [manipulation.md](../tasks/manipulation.md)、[imitation-learning.md](../methods/imitation-learning.md)

## 参考来源

- [`sources/papers/affordance_awesome_affordvla-injecting-affordance-representations-into-visi.md`](../../sources/papers/affordance_awesome_affordvla-injecting-affordance-representations-into-visi.md) — 本条目策展摘录
- [`sources/papers/affordance_awesome_catalog.md`](../../sources/papers/affordance_awesome_catalog.md) — 列表总表
- [`sources/repos/awesome-affordance-learning.md`](../../sources/repos/awesome-affordance-learning.md)
- 论文：<https://arxiv.org/abs/2605.17517>
- [arXiv PDF](https://arxiv.org/pdf/2605.17517)：已通读方法部分（实验与附录以略读为准）：§III-A–§III-D

## 推荐继续阅读

- [Awesome-Affordance-Learning 仓库](https://github.com/hq-King/Awesome-Affordance-Learning)
- [原文](https://arxiv.org/abs/2605.17517)
