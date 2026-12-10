---
type: entity
tags: [paper, curated-index, awesome-affordance-learning, affordance-learning, embodied-ai]
status: complete
updated: 2026-12-10
project_id: aff-joint-hand-motion-and-interaction-hotspots-prediction-fr
arxiv: "2204.01696"
venue: "CVPR 2022"
summary: "CVPR 2022 的 affordance 论文，清单分组：Perception（Scope: Object；Perception Subcategory: Visual · Interaction-driven）。"
related:
  - ../entities/paper-affordance-learning-embodied-ai-survey.md
  - ../overview/affordance-awesome-technology-map.md
  - ../tasks/manipulation.md
  - ../methods/vla.md
sources:
  - ../../sources/papers/affordance_awesome_joint-hand-motion-and-interaction-hotspots-prediction-fr.md
  - ../../sources/papers/affordance_awesome_catalog.md
  - ../../sources/repos/awesome-affordance-learning.md
original: ../../sources/papers/affordance_awesome_joint-hand-motion-and-interaction-hotspots-prediction-fr.md
---

# OCT

**Joint Hand Motion and Interaction Hotspots Prediction from Egocentric Videos**（CVPR 2022）收录于 [Awesome-Affordance-Learning](https://github.com/hq-King/Awesome-Affordance-Learning)，属于具身 AI affordance 学习综述的配套论文清单。本页是 **清单索引**：给出它在综述分类里的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Joint Hand Motion and Interaction Hotspots Prediction from Egocentric Videos——在清单中归入 **Perception（Scope: Object；Perception Subcategory: Visual · Interaction-driven）**（清单未附方法摘要；方法流程见「流程总览」，贡献概括以原文为准）。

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
    VID["输入：T 帧观测视频片段"] --> DET["检测器得到手 / 物体框；TSN 编码每帧特征"]
    DET --> TOK["RoIAlign 得到手、物体特征，全局特征由平均池化得到；经 MLP 成为手 / 物体 / 全局 token"]
    TOK --> ENC["Transformer 编码器：对所有 token 做时空自注意力，输出 Z1..ZT"]
    ENC --> DEC["自回归解码器：以编码器末帧输出 ZT 为 key/value 做 cross-attention，依次生成未来手特征 X(T+t)"]
    HPREV["上一步手位置 h(T+t-1)（起点为 hT）"] --> DEC
    DEC --> HVAE["手 C-VAE：以手特征 token 为条件，输出未来手位置 h(T+t)"]
    HVAE --> HPREV
    HVAE --> HTRAJ["未来手轨迹 H"]
    HTRAJ --> OVAE["物体 C-VAE：以全局 token ZgT + 未来手轨迹为条件，输出接触点"]
    ENC --> OVAE
    OVAE --> OUT["未来物体接触点 / 交互热点 O"]
```

图依据：论文 §3（问题设定与标签生成）、§4.1–§4.4 / Fig.3（HVAE→HPREV 回路依据 §4.2 自回归描述）

## 核心信息

| 字段 | 内容 |
|------|------|
| 出处 | CVPR 2022 |
| 方法名（清单标注） | OCT |
| 分组 1 | Perception · Scope: Object；Perception Subcategory: Visual · Interaction-driven |
| 论文 | <https://arxiv.org/abs/2204.01696> |

## 核心机制（归纳）

清单只给出标题、出处与分类标签，没有方法摘要；方法流程见上方「流程总览」（依据论文方法部分），实验细节请读 [原文](https://arxiv.org/abs/2204.01696)。

## 评测与指标

- 本页没有搬运原文的 benchmark 与实机指标；评测口径以 [原文](https://arxiv.org/abs/2204.01696) 为准。
- 综述本身不提供跨论文性能排名（见 [综述实体页](../entities/paper-affordance-learning-embodied-ai-survey.md)），不同设置下的数字不可直接比较。

## 与其他工作对比

- 本页不做与具体基线的数值对比；同分组横向对照见 [技术地图](../overview/affordance-awesome-technology-map.md)。
- 若站内另有这篇的深读页，以那一页为准。

## 结论

**本页只提供「OCT」在 affordance 综述清单中的坐标与原文入口，不能替代原文。**

- 可确证的有标题、出处与分类标签，以及「流程总览」所述方法流程（依据论文方法部分）；实验结果未经本页核实。
- 开源状态清单未标注，入库时未打开项目页核查，复现前请自行确认。
- 要深读：从原文入手，再回综述实体页对照 perception → reasoning → action 的位置。

## 工程实践

- **复现定位：** 已核对论文全文文本（`/tmp/b9_pdfs/2204.01696.txt`）；当前条目的原始论文/目录档案未附带可直接运行且经验证的独立官方代码仓库（或仓库尚未开源），实际工程集成建议结合原文架构图自建模块并用本库相关可运行基线交叉对比。

### 源码运行时序图

**不适用**：已核对论文全文文本（`/tmp/b9_pdfs/2204.01696.txt`），原文与 `awesome-affordance-learning` 索引页未提供可独立下载运行并对齐的开源入口仓库（或作者尚未释出可运行源码），故不生成源码运行时序图。

## 局限与风险：常见误区

1. 不要把分类标签当作论文结论；标签来自清单维护者的归类。
2. 不要把本页当作方法证明；它只是清单入口。

## 关联页面

- [Affordance 学习综述](../entities/paper-affordance-learning-embodied-ai-survey.md)
- [Awesome-Affordance-Learning 技术地图](../overview/affordance-awesome-technology-map.md)
- [manipulation.md](../tasks/manipulation.md)、[vla.md](../methods/vla.md)

## 参考来源

- [`sources/papers/affordance_awesome_joint-hand-motion-and-interaction-hotspots-prediction-fr.md`](../../sources/papers/affordance_awesome_joint-hand-motion-and-interaction-hotspots-prediction-fr.md) — 本条目策展摘录
- [`sources/papers/affordance_awesome_catalog.md`](../../sources/papers/affordance_awesome_catalog.md) — 列表总表
- [`sources/repos/awesome-affordance-learning.md`](../../sources/repos/awesome-affordance-learning.md)
- 论文：<https://arxiv.org/abs/2204.01696>
- [arXiv PDF](https://arxiv.org/pdf/2204.01696)：已通读方法部分（实验与附录以略读为准）：§3 问题设定（任务描述、训练数据生成、预处理）、§4 Object-Centric Transformer（编码器、解码器、head 网络、训练与推理）；§5 实验设置与数据集略读

## 推荐继续阅读

- [Awesome-Affordance-Learning 仓库](https://github.com/hq-King/Awesome-Affordance-Learning)
- [原文](https://arxiv.org/abs/2204.01696)
