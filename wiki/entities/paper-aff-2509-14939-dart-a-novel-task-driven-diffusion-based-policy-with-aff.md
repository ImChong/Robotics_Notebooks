---
type: entity
tags: [paper, curated-index, awesome-affordance-learning, affordance-learning, embodied-ai]
status: complete
updated: 2026-12-10
project_id: aff-dart-a-novel-task-driven-diffusion-based-policy-with-aff
arxiv: "2509.14939"
venue: "IEEE/ASME Transactions on Mechatronics 2025"
summary: "IEEE/ASME Transactions on Mechatronics 2025 的 affordance 论文，清单分组：Action（Architecture: E2E；Affordance Usage: explicit；Action Subcategory: Integrated policy · Explicit input）。"
related:
  - ../entities/paper-affordance-learning-embodied-ai-survey.md
  - ../overview/affordance-awesome-technology-map.md
  - ../tasks/manipulation.md
  - ../methods/imitation-learning.md
sources:
  - ../../sources/papers/affordance_awesome_dart-a-novel-task-driven-diffusion-based-policy-with-aff.md
  - ../../sources/papers/affordance_awesome_catalog.md
  - ../../sources/repos/awesome-affordance-learning.md
original: ../../sources/papers/affordance_awesome_dart-a-novel-task-driven-diffusion-based-policy-with-aff.md
---

# DART

**DART: A Novel Task-Driven Diffusion-Based Policy with Affordance Learning for Generalizable Manipulation of Articulated Objects**（IEEE/ASME Transactions on Mechatronics 2025）收录于 [Awesome-Affordance-Learning](https://github.com/hq-King/Awesome-Affordance-Learning)，属于具身 AI affordance 学习综述的配套论文清单。本页是 **清单索引**：给出它在综述分类里的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

DART: A Novel Task-Driven Diffusion-Based Policy with Affordance Learning for Generalizable Manipulation of Articulated Objects——在清单中归入 **Action（Architecture: E2E；Affordance Usage: explicit；Action Subcategory: Integrated policy · Explicit input）**（清单未附方法摘要；方法流程见「流程总览」，贡献概括以原文为准）。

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
    PC["物体点云观测<br/>手指被遮挡部分用正运动学 + 指节网格采样的 imagined 点云补全"]
    PN["冻结的 PointNet（分割预训练）<br/>提取视觉特征 o_pn"]
    CP["Contact Planner：PointNet++ + actionable affordance 模块<br/>逐点 affordance 得分图 → top-K 点均值<br/>得到 max-affordance point observation o_MP"]
    LTL["LTL 任务 φ → LTL progression（prog）<br/>Transformer 编码得到 LTL 表示 φ_θ"]
    PC --> PN
    PC --> CP
    PN --> ND
    CP --> ND
    LTL --> ND
    PR["本体感知 s_prop"] --> ND
    ND["Diffusion-based Policy<br/>噪声估计器 ε_ξ 经 K 步反向去噪生成动作 a"]
    ND --> ENV["环境交互 → 转移存入数据集 B"]
    ENV -->|"RL 奖励（含 LTL 额外奖励 r_φ 与靠近 o_MP 的 MPR）"| TR
    subgraph TR["训练阶段"]
        U1["更新 critic 与噪声估计器"]
        U2["Action Improvement<br/>沿 Q 值梯度改进动作"]
        U3["成功率超阈值后用接触位置更新 Contact Planner"]
    end
    TR -.->|梯度回传更新 Transformer| LTL
    U3 -.-> CP
    U1 -.-> ND
```

图依据：论文 §III Manipulation Generalization（§III-A Overview 及 Alg. 1 描述、§III-B Feature Extraction、§III-C LTL 任务表示、§III-D Contact Planner、§III-E 扩散策略与 Action Improvement，Fig. 1 / Fig. 2）

## 核心信息

| 字段 | 内容 |
|------|------|
| 出处 | IEEE/ASME Transactions on Mechatronics 2025 |
| 方法名（清单标注） | DART |
| 分组 1 | Action · Architecture: E2E；Affordance Usage: explicit；Action Subcategory: Integrated policy · Explicit input |
| 论文 | <https://arxiv.org/abs/2509.14939> |

## 核心机制（归纳）

清单只给出标题、出处与分类标签，没有方法摘要；方法流程见上文「流程总览」（依据论文方法部分），实验与结果请读 [原文](https://arxiv.org/abs/2509.14939)。

## 评测与指标

- 本页没有搬运原文的 benchmark 与实机指标；评测口径以 [原文](https://arxiv.org/abs/2509.14939) 为准。
- 综述本身不提供跨论文性能排名（见 [综述实体页](../entities/paper-affordance-learning-embodied-ai-survey.md)），不同设置下的数字不可直接比较。

## 与其他工作对比

- 本页不做与具体基线的数值对比；同分组横向对照见 [技术地图](../overview/affordance-awesome-technology-map.md)。
- 若站内另有这篇的深读页，以那一页为准。

## 结论

**本页只提供「DART」在 affordance 综述清单中的坐标与原文入口，不能替代原文。**

- 可确证的有标题、出处与分类标签，以及「流程总览」所述方法流程（依据论文方法部分）；实验结果未经本页核实。
- 开源状态清单未标注，入库时未打开项目页核查，复现前请自行确认。
- 要深读：从原文入手，再回综述实体页对照 perception → reasoning → action 的位置。

## 工程实践

- **复现定位：** 已核对论文全文文本（`/tmp/b9_pdfs/2509.14939.txt`）；当前条目的原始论文/目录档案未附带可直接运行且经验证的独立官方代码仓库（或仓库尚未开源），实际工程集成建议结合原文架构图自建模块并用本库相关可运行基线交叉对比。

### 源码运行时序图

**不适用**：已核对论文全文文本（`/tmp/b9_pdfs/2509.14939.txt`），原文与 `awesome-affordance-learning` 索引页未提供可独立下载运行并对齐的开源入口仓库（或作者尚未释出可运行源码），故不生成源码运行时序图。

## 局限与风险：常见误区

1. 不要把分类标签当作论文结论；标签来自清单维护者的归类。
2. 不要把本页当作方法证明；它只是清单入口。

## 关联页面

- [Affordance 学习综述](../entities/paper-affordance-learning-embodied-ai-survey.md)
- [Awesome-Affordance-Learning 技术地图](../overview/affordance-awesome-technology-map.md)
- [manipulation.md](../tasks/manipulation.md)、[imitation-learning.md](../methods/imitation-learning.md)

## 参考来源

- [`sources/papers/affordance_awesome_dart-a-novel-task-driven-diffusion-based-policy-with-aff.md`](../../sources/papers/affordance_awesome_dart-a-novel-task-driven-diffusion-based-policy-with-aff.md) — 本条目策展摘录
- [`sources/papers/affordance_awesome_catalog.md`](../../sources/papers/affordance_awesome_catalog.md) — 列表总表
- [`sources/repos/awesome-affordance-learning.md`](../../sources/repos/awesome-affordance-learning.md)
- 论文：<https://arxiv.org/abs/2509.14939>
- [arXiv PDF](https://arxiv.org/pdf/2509.14939)：已通读方法部分（实验与附录以略读为准）：§II 预备知识、§III Manipulation Generalization（§III-A 至 §III-F）

## 推荐继续阅读

- [Awesome-Affordance-Learning 仓库](https://github.com/hq-King/Awesome-Affordance-Learning)
- [原文](https://arxiv.org/abs/2509.14939)
