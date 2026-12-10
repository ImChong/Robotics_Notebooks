---
type: entity
tags: [paper, curated-index, awesome-affordance-learning, affordance-learning, embodied-ai]
status: complete
updated: 2026-12-10
project_id: aff-grounding-language-with-visual-affordances-over-unstruct
arxiv: "2210.01911"
venue: "ICRA 2023"
summary: "ICRA 2023 的 affordance 论文，清单分组：Action（Architecture: E2E；Affordance Usage: implicit；Action Subcategory: Integrated policy · Implicit representation）。"
related:
  - ../entities/paper-affordance-learning-embodied-ai-survey.md
  - ../overview/affordance-awesome-technology-map.md
  - ../tasks/manipulation.md
  - ../methods/imitation-learning.md
sources:
  - ../../sources/papers/affordance_awesome_grounding-language-with-visual-affordances-over-unstruct.md
  - ../../sources/papers/affordance_awesome_catalog.md
  - ../../sources/repos/awesome-affordance-learning.md
original: ../../sources/papers/affordance_awesome_grounding-language-with-visual-affordances-over-unstruct.md
---

# HULC++

**Grounding Language with Visual Affordances over Unstructured Data**（ICRA 2023）收录于 [Awesome-Affordance-Learning](https://github.com/hq-King/Awesome-Affordance-Learning)，属于具身 AI affordance 学习综述的配套论文清单。本页是 **清单索引**：给出它在综述分类里的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Grounding Language with Visual Affordances over Unstructured Data——在清单中归入 **Action（Architecture: E2E；Affordance Usage: implicit；Action Subcategory: Integrated policy · Implicit representation）**（清单未附方法摘要；方法流程见「流程总览」，贡献概括以原文为准）。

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
    PLAY["无结构遥操作 play 数据（&lt;1% 序列带语言标注）"] --> EXT["以夹爪闭合信号为启发式：把末端位置投影到相机图像，得到像素标注 + 语言指令"]
    EXT --> AFF["训练 affordance 模型 Fa(I,l)：U-Net 编码器-解码器，语言条件化"]
    AFF --> HEAD1["视觉头：逐像素 afforded 热图 A"]
    AFF --> HEAD2["深度头：预测高斯分布，采样得深度估计 d"]
    IN["测试：静态相机图像 + 语言指令"] --> AFF
    HEAD1 --> LOC["选取 afforded 像素，结合深度 d 得到 3D 目标位置"]
    HEAD2 --> LOC
    LOC --> SW{"末端投影像素与预测像素距离大于阈值？"}
    SW -- 是 --> MOD["基于模型的规划 πmod 移动到预测位置"]
    SW -- 否 --> FREE["语言条件模仿学习策略 πfree（HULC 基础，RGB 来自夹爪与静态相机）"]
    MOD --> FREE
    PLAY --> FREE
    LLM["可选：LLM 把抽象指令分解为一串子任务指令"] --> IN
```

图依据：论文 §III-A 至 §III-D / Fig.3（图中 LLM 到指令输入的箭头为按 §III-D 概述的归纳）

## 核心信息

| 字段 | 内容 |
|------|------|
| 出处 | ICRA 2023 |
| 方法名（清单标注） | HULC++ |
| 分组 1 | Action · Architecture: E2E；Affordance Usage: implicit；Action Subcategory: Integrated policy · Implicit representation |
| 论文 | <https://arxiv.org/abs/2210.01911> |

## 核心机制（归纳）

清单只给出标题、出处与分类标签，没有方法摘要；方法流程见上方「流程总览」（依据论文方法部分），实验细节请读 [原文](https://arxiv.org/abs/2210.01911)。

## 评测与指标

- 本页没有搬运原文的 benchmark 与实机指标；评测口径以 [原文](https://arxiv.org/abs/2210.01911) 为准。
- 综述本身不提供跨论文性能排名（见 [综述实体页](../entities/paper-affordance-learning-embodied-ai-survey.md)），不同设置下的数字不可直接比较。

## 与其他工作对比

- 本页不做与具体基线的数值对比；同分组横向对照见 [技术地图](../overview/affordance-awesome-technology-map.md)。
- 若站内另有这篇的深读页，以那一页为准。

## 结论

**本页只提供「HULC++」在 affordance 综述清单中的坐标与原文入口，不能替代原文。**

- 可确证的有标题、出处与分类标签，以及「流程总览」所述方法流程（依据论文方法部分）；实验结果未经本页核实。
- 开源状态清单未标注，入库时未打开项目页核查，复现前请自行确认。
- 要深读：从原文入手，再回综述实体页对照 perception → reasoning → action 的位置。

## 工程实践

- **复现定位：** 已核对论文全文文本（`/tmp/b9_pdfs/2210.01911.txt`）；当前条目的原始论文/目录档案未附带可直接运行且经验证的独立官方代码仓库（或仓库尚未开源），实际工程集成建议结合原文架构图自建模块并用本库相关可运行基线交叉对比。

### 源码运行时序图

**不适用**：已核对论文全文文本（`/tmp/b9_pdfs/2210.01911.txt`），原文与 `awesome-affordance-learning` 索引页未提供可独立下载运行并对齐的开源入口仓库（或作者尚未释出可运行源码），故不生成源码运行时序图。

## 局限与风险：常见误区

1. 不要把分类标签当作论文结论；标签来自清单维护者的归类。
2. 不要把本页当作方法证明；它只是清单入口。

## 关联页面

- [Affordance 学习综述](../entities/paper-affordance-learning-embodied-ai-survey.md)
- [Awesome-Affordance-Learning 技术地图](../overview/affordance-awesome-technology-map.md)
- [manipulation.md](../tasks/manipulation.md)、[imitation-learning.md](../methods/imitation-learning.md)

## 参考来源

- [`sources/papers/affordance_awesome_grounding-language-with-visual-affordances-over-unstruct.md`](../../sources/papers/affordance_awesome_grounding-language-with-visual-affordances-over-unstruct.md) — 本条目策展摘录
- [`sources/papers/affordance_awesome_catalog.md`](../../sources/papers/affordance_awesome_catalog.md) — 列表总表
- [`sources/repos/awesome-affordance-learning.md`](../../sources/repos/awesome-affordance-learning.md)
- 论文：<https://arxiv.org/abs/2210.01911>
- [arXiv PDF](https://arxiv.org/pdf/2210.01911)：已通读方法部分（实验与附录以略读为准）：§III Method（A 从无结构数据提取 affordance、B 语言条件视觉 affordance 模型、C 低层策略、D LLM 指令分解）；§IV 实验略读

## 推荐继续阅读

- [Awesome-Affordance-Learning 仓库](https://github.com/hq-King/Awesome-Affordance-Learning)
- [原文](https://arxiv.org/abs/2210.01911)
