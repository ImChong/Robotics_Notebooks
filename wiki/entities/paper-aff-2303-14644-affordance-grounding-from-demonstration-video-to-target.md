---
type: entity
tags: [paper, curated-index, awesome-affordance-learning, affordance-learning, embodied-ai]
status: complete
updated: 2026-12-10
project_id: aff-affordance-grounding-from-demonstration-video-to-target
arxiv: "2303.14644"
venue: "CVPR 2023"
summary: "CVPR 2023 的 affordance 论文，清单分组：Perception（Scope: Object；Perception Subcategory: Interaction-driven）。"
related:
  - ../entities/paper-affordance-learning-embodied-ai-survey.md
  - ../overview/affordance-awesome-technology-map.md
  - ../tasks/manipulation.md
  - ../methods/vla.md
sources:
  - ../../sources/papers/affordance_awesome_affordance-grounding-from-demonstration-video-to-target.md
  - ../../sources/papers/affordance_awesome_catalog.md
  - ../../sources/repos/awesome-affordance-learning.md
original: ../../sources/papers/affordance_awesome_affordance-grounding-from-demonstration-video-to-target.md
---

# Afformer

**Affordance Grounding From Demonstration Video To Target Image**（CVPR 2023）收录于 [Awesome-Affordance-Learning](https://github.com/hq-King/Awesome-Affordance-Learning)，属于具身 AI affordance 学习综述的配套论文清单。本页是 **清单索引**：给出它在综述分类里的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Affordance Grounding From Demonstration Video To Target Image——在清单中归入 **Perception（Scope: Object；Perception Subcategory: Interaction-driven）**（清单未附方法摘要；方法流程见「流程总览」，贡献概括以原文为准）。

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
    subgraph PRE["MaskAHand 自监督预训练（§4）"]
        LV["长演示视频"] --> HD["手交互检测器（100DOH 上训练的 Faster R-CNN）：手框 + 交互状态"]
        HD --> CL["手交互片段挖掘：32 帧一段、步长 16、交互分数阈值 0.99，作为视频 V"]
        CL --> SY["合成目标图像 I：选含交互手的帧 → 遮挡手区域（手上下文掩码）→ 加随机上下文掩码 → 随机透视变换"]
        SY --> GT["手框掩码（同样透视变换、高斯模糊）作为伪 GT 热图"]
    end
    subgraph AF["Afformer（§3）"]
        E["视频 / 图像共享编码器（多尺度特征）"] --> DEC["多尺度细粒度解码器：图像自注意力 + 以图像为 query、视频为 key/value 的交叉注意力，逐级上采样"]
        DEC --> PH["预测头：反卷积出热图 H；MLP + 池化出动作类别 A"]
    end
    CL --> E
    SY --> E
    PH --> KL["KL 散度热图损失"]
    GT --> KL
    KL --> ZS["预训练后可零样本做 video-to-image affordance grounding，或用监督数据微调"]
```

图依据：论文 §3.1–3.2（Fig.2）、§4.1–4.3（Fig.3）

## 核心信息

| 字段 | 内容 |
|------|------|
| 出处 | CVPR 2023 |
| 方法名（清单标注） | Afformer |
| 分组 1 | Perception · Scope: Object；Perception Subcategory: Interaction-driven |
| 论文 | <https://arxiv.org/abs/2303.14644> |

## 核心机制（归纳）

清单只给出标题、出处与分类标签，**没有**方法摘要。方法流程见上方「流程总览」（依据论文方法部分）；需要机制与实验请读 [原文](https://arxiv.org/abs/2303.14644)。

## 评测与指标

- 本页没有搬运原文的 benchmark 与实机指标；评测口径以 [原文](https://arxiv.org/abs/2303.14644) 为准。
- 综述本身不提供跨论文性能排名（见 [综述实体页](../entities/paper-affordance-learning-embodied-ai-survey.md)），不同设置下的数字不可直接比较。

## 与其他工作对比

- 本页不做与具体基线的数值对比；同分组横向对照见 [技术地图](../overview/affordance-awesome-technology-map.md)。
- 若站内另有这篇的深读页，以那一页为准。

## 结论

**本页只提供「Afformer」在 affordance 综述清单中的坐标与原文入口，不能替代原文。**

- 可确证的有标题、出处与分类标签，以及「流程总览」所述方法流程（依据论文方法部分）；实验结果未经本页核实。
- 开源状态清单未标注，入库时未打开项目页核查，复现前请自行确认。
- 要深读：从原文入手，再回综述实体页对照 perception → reasoning → action 的位置。

## 工程实践

- **官方代码与运行检查：** 官方实现位于 <https://github.com/showlab/Afformer>，已完成仓库目录、README 与核心入口脚本静态核对；使用前须自行准备对应数据集与预训练权重并确认各下游依赖许可。

### 源码运行时序图

依据 `showlab/Afformer` `main.py` 与 `demo.py`（基于 PyTorch Lightning 2.0），展示示范视频交互动作知识向目标静止图像迁移的训练与演示链路。

```mermaid
sequenceDiagram
  autonumber
  participant Entry as "main.py / demo.py (PyTorch Lightning 2.0)"
  participant Data as "datasets/opra (视频 + 目标图)"
  participant Model as "Afformer 跨视图接地网络"
  Entry->>Data: 读取交互示范视频帧与候选目标静帧及 OPRA/EPIC 标注
  Entry->>Model: 执行弱监督视觉表征对齐与局部交互热图回归
  Model-->>Entry: 输出目标图像 Affordance 激活热图与定位评测指标
```

## 局限与风险：常见误区

1. 不要把分类标签当作论文结论；标签来自清单维护者的归类。
2. 不要把本页当作方法证明；它只是清单入口。

## 关联页面

- [Affordance 学习综述](../entities/paper-affordance-learning-embodied-ai-survey.md)
- [Awesome-Affordance-Learning 技术地图](../overview/affordance-awesome-technology-map.md)
- [manipulation.md](../tasks/manipulation.md)、[vla.md](../methods/vla.md)

## 参考来源

- [`sources/papers/affordance_awesome_affordance-grounding-from-demonstration-video-to-target.md`](../../sources/papers/affordance_awesome_affordance-grounding-from-demonstration-video-to-target.md) — 本条目策展摘录
- [`sources/papers/affordance_awesome_catalog.md`](../../sources/papers/affordance_awesome_catalog.md) — 列表总表
- [`sources/repos/awesome-affordance-learning.md`](../../sources/repos/awesome-affordance-learning.md)
- 论文：<https://arxiv.org/abs/2303.14644>
- [arXiv PDF](https://arxiv.org/pdf/2303.14644)：已通读方法部分（实验与附录以略读为准）：§3 Affordance Transformer、§4 Masked Affordance Hand Grounding、§5.1 实验设置

## 推荐继续阅读

- [Awesome-Affordance-Learning 仓库](https://github.com/hq-King/Awesome-Affordance-Learning)
- [原文](https://arxiv.org/abs/2303.14644)
