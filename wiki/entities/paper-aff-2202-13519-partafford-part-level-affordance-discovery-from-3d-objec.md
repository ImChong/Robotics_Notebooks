---
type: entity
tags: [paper, curated-index, awesome-affordance-learning, affordance-learning, embodied-ai]
status: complete
updated: 2026-12-10
project_id: aff-partafford-part-level-affordance-discovery-from-3d-objec
arxiv: "2202.13519"
venue: "ECCVW 2022"
summary: "ECCVW 2022 的 affordance 论文，清单分组：Perception（Scope: Object；Perception Subcategory: Spatial） ｜ Datasets / Benchmarks（Data Modality: 3D）。"
related:
  - ../entities/paper-affordance-learning-embodied-ai-survey.md
  - ../overview/affordance-awesome-technology-map.md
  - ../tasks/manipulation.md
  - ../methods/vla.md
sources:
  - ../../sources/papers/affordance_awesome_partafford-part-level-affordance-discovery-from-3d-objec.md
  - ../../sources/papers/affordance_awesome_catalog.md
  - ../../sources/repos/awesome-affordance-learning.md
original: ../../sources/papers/affordance_awesome_partafford-part-level-affordance-discovery-from-3d-objec.md
---

# PartAfford

**PartAfford: Part-level Affordance Discovery from 3D Objects**（ECCVW 2022）收录于 [Awesome-Affordance-Learning](https://github.com/hq-King/Awesome-Affordance-Learning)，属于具身 AI affordance 学习综述的配套论文清单。本页是 **清单索引**：给出它在综述分类里的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

PartAfford: Part-level Affordance Discovery from 3D Objects——在清单中归入 **Perception（Scope: Object；Perception Subcategory: Spatial） ｜ Datasets / Benchmarks（Data Modality: 3D）**（清单未附方法摘要；方法流程见「流程总览」，贡献概括以原文为准）。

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
    V["输入：3D 物体体素 V（32^3）<br/>+ 物体级 affordance 标签集合 A"] --> ENC
    subgraph ENC["Abstraction Encoder（无监督抽象）"]
        F["特征提取：5 层 3D CNN<br/>+ 绝对位置编码"] --> SA["3D Slot Attention<br/>M 个 slot，GRU 迭代 T 次，slot 竞争覆盖输入几何"]
    end
    SA --> DEC
    subgraph DEC["Affordance Decoder（三分支，参数跨 slot 共享）"]
        R["3D Part Reconstruction<br/>3 层转置卷积 + MLP，输出每 slot 体素值与 mask"]
        P["Affordance Prediction<br/>两层 MLP，每 slot 预测一个 affordance 标签"]
        C["Cuboidal Primitive Regularization<br/>每 slot 预测长方体：尺度向量 s + 四元数 r"]
    end
    R --> CMP["softmax 归一化 mask，加权求和<br/>合成完整 3D 物体 V̂"]
    CMP --> LR["L_recon：BCE(V, V̂)，自监督分部"]
    P --> HM["匈牙利匹配：预测集合 vs 标签集合 A<br/>L_pred（集合监督，无逐体素标签）"]
    C --> LC["L_cuboid：长方体拟合重建部件"]
    R --> LC
    LR --> TOT["L_total = λ_recon L_recon + λ_pred L_pred + λ_cuboid L_cuboid"]
    HM --> TOT
    LC --> TOT
    SA -.-> OUT["输出：每个 slot 对应一个部件及其 affordance"]
```

图依据：论文 §4 Method / Fig.2（编码器 §4.1，解码器三分支 §4.2，总损失 §4.3）

## 核心信息

| 字段 | 内容 |
|------|------|
| 出处 | ECCVW 2022 |
| 方法名（清单标注） | PartAfford |
| 分组 1 | Perception · Scope: Object；Perception Subcategory: Spatial |
| 分组 2 | Datasets / Benchmarks · Data Modality: 3D |
| 论文 | <https://arxiv.org/abs/2202.13519> |

## 核心机制（归纳）

清单本身只给出标题、出处与分类标签；方法流程见上文「流程总览」，实验细节请读 [原文](https://arxiv.org/abs/2202.13519)。

## 评测与指标

- 本页没有搬运原文的 benchmark 与实机指标；评测口径以 [原文](https://arxiv.org/abs/2202.13519) 为准。
- 综述本身不提供跨论文性能排名（见 [综述实体页](../entities/paper-affordance-learning-embodied-ai-survey.md)），不同设置下的数字不可直接比较。

## 与其他工作对比

- 本页不做与具体基线的数值对比；同分组横向对照见 [技术地图](../overview/affordance-awesome-technology-map.md)。
- 若站内另有这篇的深读页，以那一页为准。

## 结论

**本页只提供「PartAfford」在 affordance 综述清单中的坐标与原文入口，不能替代原文。**

- 可确证的有标题、出处与分类标签，以及「流程总览」所述方法流程（依据论文方法部分）；实验结果未经本页核实。
- 开源状态清单未标注，入库时未打开项目页核查，复现前请自行确认。
- 要深读：从原文入手，再回综述实体页对照 perception → reasoning → action 的位置。

## 工程实践

- **复现定位：** 已核对论文全文文本（`/tmp/b9_pdfs/2202.13519.txt`）；当前条目的原始论文/目录档案未附带可直接运行且经验证的独立官方代码仓库（或仓库尚未开源），实际工程集成建议结合原文架构图自建模块并用本库相关可运行基线交叉对比。

### 源码运行时序图

**不适用**：已核对论文全文文本（`/tmp/b9_pdfs/2202.13519.txt`），原文与 `awesome-affordance-learning` 索引页未提供可独立下载运行并对齐的开源入口仓库（或作者尚未释出可运行源码），故不生成源码运行时序图。

## 局限与风险：常见误区

1. 不要把分类标签当作论文结论；标签来自清单维护者的归类。
2. 不要把本页当作方法证明；它只是清单入口。

## 关联页面

- [Affordance 学习综述](../entities/paper-affordance-learning-embodied-ai-survey.md)
- [Awesome-Affordance-Learning 技术地图](../overview/affordance-awesome-technology-map.md)
- [manipulation.md](../tasks/manipulation.md)、[vla.md](../methods/vla.md)

## 参考来源

- [`sources/papers/affordance_awesome_partafford-part-level-affordance-discovery-from-3d-objec.md`](../../sources/papers/affordance_awesome_partafford-part-level-affordance-discovery-from-3d-objec.md) — 本条目策展摘录
- [`sources/papers/affordance_awesome_catalog.md`](../../sources/papers/affordance_awesome_catalog.md) — 列表总表
- [`sources/repos/awesome-affordance-learning.md`](../../sources/repos/awesome-affordance-learning.md)
- 论文：<https://arxiv.org/abs/2202.13519>
- [arXiv PDF](https://arxiv.org/pdf/2202.13519)：已通读方法部分（实验与附录以略读为准）：§3 Task Definition、§4 Method（4.1–4.3）、§5 Part Affordance Dataset（略读）

## 推荐继续阅读

- [Awesome-Affordance-Learning 仓库](https://github.com/hq-King/Awesome-Affordance-Learning)
- [原文](https://arxiv.org/abs/2202.13519)
